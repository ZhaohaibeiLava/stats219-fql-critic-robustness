"""Package the exact LaTeX dependencies, without raw experiments or old assets."""
import re
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def main():
    pending = [Path('main.tex')]
    files = {Path('README.md'), Path('neurips_2025.sty'),
             Path('generated/mechanism_provenance.json'),
             Path('generated/mechanism_check.json')}
    if (HERE/'generated/report_validation.json').exists():
        files.add(Path('generated/report_validation.json'))
    while pending:
        relative = pending.pop()
        if relative in files:
            continue
        text = (HERE / relative).read_text()
        files.add(relative)
        for name in re.findall(r'\\input\{([^}]+)\}', text):
            path = Path(name)
            if not path.suffix:
                path = path.with_suffix('.tex')
            pending.append(path)
        for name in re.findall(r'\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}', text):
            files.add(Path(name))
    for path in files:
        if path.is_absolute() or '..' in path.parts or not (HERE / path).is_file():
            raise ValueError(f'Unsafe or missing report dependency: {path}')
    output = ROOT / 'output/Stats219_Final_Report_Overleaf.zip'
    output.parent.mkdir(exist_ok=True)
    with ZipFile(output, 'w', ZIP_DEFLATED) as archive:
        for path in sorted(files):
            archive.write(HERE / path, path.as_posix())
    with ZipFile(output) as archive:
        assert archive.testzip() is None
        assert set(archive.namelist()) == {path.as_posix() for path in files}
    print(f'PASS: {len(files)} self-contained LaTeX files packaged in {output.name}.')


if __name__ == '__main__':
    main()
