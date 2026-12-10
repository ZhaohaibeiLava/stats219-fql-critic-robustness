"""Independent action optimization and explicit analytic/learned critic controls."""
from copy import deepcopy
import math

import numpy as np
import torch
from torch import nn

from src.bc_flow import network
from src.critical_region import Geometry
from src.environment import encode_states


class AnalyticLandscape:
    def __init__(self,scale=1.,delta=.6,accessible=False):
        self.geometry=Geometry(scale)
        self.delta=delta
        self.accessible=accessible
        good,bad=self.geometry.centers
        self.bad=bad
        self.high=self.geometry.score(delta)(bad[:,None])[:,0]
        self.low=self.geometry.score(delta)(good[:,None])[:,0]
        if accessible:
            assert np.all(self.high>self.low) and np.all(self.low>.1)
            self.variance=-(bad-good)**2/(2*np.log((self.low-.1)/(self.high-.1)))

    def evaluate(self,a,order=2):
        a=np.asarray(a,dtype=np.float64)
        shape=(3,)+(1,)*(a.ndim-1)
        if self.accessible:
            b=self.bad.reshape(shape);var=self.variance.reshape(shape)
            p=(self.high-.1).reshape(shape)*np.exp(-.5*(a-b)**2/var)
            first=-(a-b)/var*p if order>=1 else None
            second=((a-b)**2/var**2-1/var)*p if order>=2 else None
            return .1+p,first,second
        good,bad=(v.reshape(shape) for v in self.geometry.centers)
        value=np.full_like(a,.1)
        first=np.zeros_like(a) if order>=1 else None
        second=np.zeros_like(a) if order>=2 else None
        for height,center,width in ((.9,good,.2),(.4,bad,.25),(self.delta,bad,.06)):
            v=(a-center)/width
            p=height*np.exp(-.5*v*v)
            value+=p
            if order>=1:first+=-v/width*p
            if order>=2:second+=(v*v-1)/width**2*p
        return value,first,second

    def score(self,a):
        return self.evaluate(a,order=0)[0]

    def curvature(self,alpha=0):
        if self.accessible:
            return (self.high-.1)/self.variance+2*alpha
        return np.full(3,.9/.2**2+.4/.25**2+self.delta/.06**2+2*alpha)

    def torch_score(self,states,a):
        if not self.accessible:
            return self.geometry.torch_score(self.delta)(states,a)
        ids=torch.as_tensor(states,device=a.device)
        b=a.new_tensor(self.bad)[ids]
        var=a.new_tensor(self.variance)[ids]
        high=a.new_tensor(self.high)[ids]
        return .1+(high-.1)*torch.exp(-.5*(a-b).square()/var)


def independent_numpy(landscape,initial,teacher,alpha,method,rate,checkpoints):
    """Each action has its own update/moments; no shared actor parameters."""
    a=np.array(initial,dtype=np.float64,copy=True)
    initial=np.array(initial,dtype=np.float64,copy=True)
    first=np.zeros_like(a);second=np.zeros_like(a)
    steps=tuple(checkpoints)
    snapshots=[a.copy()];diagnostics=[]
    old_value=landscape.score(a)-alpha*(a-teacher)**2
    violations=0;largest_decrease=0.;first_rms=None
    for k in range(1,max(steps)+1):
        grad=landscape.evaluate(a,order=1)[1]-2*alpha*(a-teacher)
        if method=='pg':
            update=rate*grad
        elif method=='adam':
            first=.9*first+.1*grad;second=.999*second+.001*grad**2
            update=rate*(first/(1-.9**k))/(np.sqrt(second/(1-.999**k))+1e-8)
        else:
            raise ValueError(method)
        proposed=np.clip(a+update,-2,2)
        if k==1:first_rms=float(np.sqrt(np.mean((proposed-a)**2)))
        new_value=landscape.score(proposed)-alpha*(proposed-teacher)**2
        decrease=new_value-old_value
        violations+=int(np.sum(decrease < -1e-10))
        largest_decrease=min(largest_decrease,float(decrease.min()))
        a=proposed;old_value=new_value
        if k in steps:
            snapshots.append(a.copy())
            current_grad=landscape.evaluate(a,order=1)[1]-2*alpha*(a-teacher)
            projected=np.clip(a+current_grad,-2,2)-a
            diagnostics.append(dict(steps=k,mean_objective=float(old_value.mean()),
                projected_gradient_rms=float(np.sqrt(np.mean(projected**2))),
                projected_gradient_max=float(np.max(np.abs(projected))),
                objective_decrease_events=violations,largest_objective_decrease=largest_decrease))
    assert len(snapshots)==len(steps)
    return np.stack(snapshots),dict(first_step_rms=first_rms,checkpoints=diagnostics)


def basin_reference(landscape,initial):
    """Asymptotic 1-D gradient-ascent destinations, alpha=0 only.

    Bracket all sign-changing stationary points; classify by derivative signs.
    This is a diagnostic for scalar gradient flow, not neural/Adam convergence.
    """
    grid=np.linspace(-2,2,40001)
    values=np.broadcast_to(grid,(3,len(grid)))
    gradient=landscape.evaluate(values,order=1)[1]
    result=np.empty_like(initial,dtype=np.float64)
    records=[]
    for state in range(3):
        points=[]
        changes=np.flatnonzero(gradient[state,:-1]*gradient[state,1:]<0)
        for index in changes:
            lo,hi=grid[index],grid[index+1]
            sign=gradient[state,index]
            for _ in range(60):
                mid=(lo+hi)/2
                probe=np.zeros((3,1));probe[state,0]=mid
                g=landscape.evaluate(probe,order=1)[1][state,0]
                if g*sign>0:lo=mid
                else:hi=mid
            points.append((lo+hi)/2)
        exact=grid[np.abs(gradient[state])<1e-14]
        for p in exact:
            if -1.999<p<1.999 and (not points or min(abs(p-v) for v in points)>1e-5):
                probe=np.zeros((3,3));probe[state]=[p-1e-5,p,p+1e-5]
                gg=landscape.evaluate(probe,order=1)[1][state]
                if gg[0]*gg[2]<0:points.append(float(p))
        points=np.array(sorted(points))
        destinations=np.concatenate(([-2.],points,[2.]))
        g=landscape.evaluate(initial,order=1)[1][state]
        right=np.searchsorted(destinations,initial[state],side='right').clip(1,len(destinations)-1)
        result[state]=np.where(g>=0,destinations[right],destinations[right-1])
        for p in points:
            at_root=(np.abs(initial[state]-p)<1e-10)&(np.abs(g)<1e-9)
            result[state]=np.where(at_root,p,result[state])
        for p in points:
            probe=np.zeros((3,1));probe[state,0]=p
            val,deriv,curv=landscape.evaluate(probe)
            records.append(dict(state=state,action=float(p),score=float(val[state,0]),
                gradient=float(deriv[state,0]),curvature=float(curv[state,0]),
                type='maximum' if curv[state,0]<0 else 'minimum'))
    return result,records


class RegressionCritic(nn.Module):
    def __init__(self,hidden=64):
        super().__init__();self.model=network(4,hidden)

    def forward(self,states,a):
        states=states.expand_as(a).reshape(-1)
        shape=a.shape
        x=torch.cat((encode_states(states,dtype=a.dtype),a.reshape(-1,1)),dim=1)
        return self.model(x).reshape(shape)


def critic_curvature_bound(critic):
    """Global scalar-action second-derivative bound for two SiLU hidden layers.

    |silu'|<=1+1/e; |silu''|<=1/2+1/e, using sigmoid'(x)<=exp(-|x|).
    Propagate componentwise absolute derivative bounds through the affine layers.
    """
    w1=critic.model[0].weight.detach().double().numpy()[:,-1]
    w2=np.abs(critic.model[2].weight.detach().double().numpy())
    w3=np.abs(critic.model[4].weight.detach().double().numpy()[0])
    c1=1+1/math.e;c2=.5+1/math.e
    first=c1*np.abs(w1);second=c2*w1**2
    h_first=w2@first;h_second=w2@second
    return float(w3@(c2*h_first**2+c1*h_second))


def critic_numpy(critic):
    frozen=deepcopy(critic).double().eval().requires_grad_(False)
    def score(a):
        a=np.asarray(a,dtype=np.float64)
        shape=a.shape
        tensor=torch.from_numpy(a.reshape(3,-1).copy())
        states=torch.arange(3)[:,None]
        with torch.no_grad():
            values=torch.cat([frozen(states,b) for b in tensor.split(4096,dim=1)],dim=1)
        return values.numpy().reshape(shape)
    return score


def guidance_inputs_without_targets(steps,batch,generator,original_steps=1200):
    """Exactly preserve states/noise streams; valid only when alpha=0."""
    chunks=[]
    for n in (min(steps,original_steps),max(steps-original_steps,0)):
        if n:
            states=torch.randint(3,(n,batch),generator=generator)
            z=torch.randn(n,batch,generator=generator)
            chunks.append((states,z,torch.zeros_like(z)))
    return tuple(torch.cat([chunk[j] for chunk in chunks]) for j in range(3))


def independent_torch(critic,initial,teacher,alpha,method,rate,checkpoints):
    """Frozen learned critic; all action moments independent; PG uses backtracking."""
    model=deepcopy(critic).double().eval().requires_grad_(False)
    a=torch.as_tensor(np.array(initial,copy=True),dtype=torch.float64)
    target=torch.as_tensor(teacher,dtype=torch.float64)
    states=torch.arange(3)[:,None]
    first=torch.zeros_like(a);second=torch.zeros_like(a)
    snapshots=[a.numpy().copy()];diagnostics=[]
    rejected=0;decreases=0
    for k in range(1,max(checkpoints)+1):
        a=a.detach().requires_grad_(True)
        objective=model(states,a)-alpha*(a-target).square()
        grad,=torch.autograd.grad(objective.sum(),a)
        with torch.no_grad():
            if method=='pg':
                lr=torch.full_like(a,rate)
                proposed=(a+lr*grad).clamp(-2,2)
                value=model(states,proposed)-alpha*(proposed-target).square()
                invalid=value<objective+1e-4*grad*(proposed-a)-1e-12
                for _ in range(20):
                    if not invalid.any():break
                    rejected+=int(invalid.sum())
                    lr=torch.where(invalid,lr/2,lr)
                    proposed=(a+lr*grad).clamp(-2,2)
                    value=model(states,proposed)-alpha*(proposed-target).square()
                    invalid=value<objective+1e-4*grad*(proposed-a)-1e-12
                proposed=torch.where(invalid,a,proposed)
            elif method=='adam':
                first=.9*first+.1*grad;second=.999*second+.001*grad.square()
                proposed=(a+rate*(first/(1-.9**k))/(torch.sqrt(second/(1-.999**k))+1e-8)).clamp(-2,2)
            else:raise ValueError(method)
            new=model(states,proposed)-alpha*(proposed-target).square()
            decreases+=int((new<objective-1e-10).sum())
            a=proposed.detach()
        if k in checkpoints:
            snapshots.append(a.numpy().copy())
            diagnostics.append(dict(steps=k,mean_objective=float(new.mean()),
                objective_decrease_events=decreases,backtracking_events=rejected))
    assert len(snapshots)==len(checkpoints)
    assert all(p.grad is None for p in model.parameters())
    return np.stack(snapshots),diagnostics
