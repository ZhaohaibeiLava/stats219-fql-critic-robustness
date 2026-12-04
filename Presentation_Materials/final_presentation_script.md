# Stats 219 Final Presentation — Speaking Script

Lezhi Li · Experimental Design, Results, Takeaways and Discussion

## Experimental Design · 0:00–0:53

Thanks. To see how critic errors affect the two methods, we built a one-step task with three states and a continuous action. The episode ends after one action, so the immediate reward is the true return.

We started with an exact critic and added two kinds of error. The bump on this slide shows local overestimation. It gives a narrow region around a suboptimal action an artificially high score. Smooth error changes scores more gradually across actions.

Both methods share the same frozen behavior flow and critic score. FQL uses the critic's gradient to train its one-step actor. IFQL uses the critic at evaluation to rank 32 sampled actions. We score both using the true reward and repeat the comparison across 20 seeds.

## True Return · 0:53–1:36

First, which method gets the higher true return? With the exact critic, IFQL starts at about 0.99, compared with 0.66 for FQL.

*Point to the left panel.*

When the local bump reaches 0.6, IFQL drops to about 0.53, while FQL is still at about 0.65. The lead flips.

*Point to the right panel.*

Under smooth error, IFQL keeps the higher average return at every strength we tested. At a smooth error level of 0.3, it gets 0.82 versus 0.59 for FQL. That still leaves a question. How much did each method lose from its own starting point?

## Paired Return Decrease · 1:36–2:12

For each seed, we measured each method's drop from its own clean baseline. A positive value here means IFQL lost more. At a local bump height of 0.6, IFQL lost about 0.45 more than FQL. At a smooth error level of 0.3, IFQL also lost more on average, by about 0.11. Its bigger head start explains why it can lose more and still finish ahead.

## Candidate Losses · 2:12–2:56

So why did IFQL drop so sharply under local overestimation? We looked at the very same 32 candidates. If we'd ranked them using the true reward, the best candidate would have been almost optimal. The gap to the optimum was only about 0.007.

But when the critic ranked those candidates at a bump height of 0.6, its choice gave up about 0.47 in true return. The good action was already in the pool. The inflated scores made worse actions look better.

## Takeaways and Discussion · 2:56–3:40

We also tried 128 candidates. With an exact critic, that brought IFQL even closer to the optimum. With strong local overestimation, it led to a larger drop in true return.

So the comparison depends on the shape and strength of the critic error. And a higher return under error and a smaller drop from baseline are two different things. Our one-step setup isolates how the policies use the critic. How these effects play out when a critic learns through many steps is still an open question. Thank you.
