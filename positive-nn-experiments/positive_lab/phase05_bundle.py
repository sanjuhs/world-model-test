"""Build a local review copy with the screen's code and measured results."""
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

from . import phase05_report as report

HERE = Path(__file__).resolve().parent
RUN = report.ROOT
ZIP = RUN/'phase05-review.zip'


def files():
    yield from HERE.glob('phase05*.py')
    yield from HERE.glob('test_phase05*.py')
    for name in ('PHASE05.md','PHASE0.md','NOUN_PROBE.md','phase05_view.html','phase0_model.py',
                 'phase0_train.py','phase0_health.py','phase0_binding.py','phase0_binding_errors.py',
                 'phase0_evidence.py','phase2_qa.py','qa_exam.py','evidence_check.py','phase2_train.py',
                 'progression.py','network.py','controls.py','tied_lm.py','context_check.py',
                 'long_context.py','final_exam.py','examiner.py','social_exam.py','noun_probe.py',
                 'word_units.py','varied_run.py','runs/phase0/README.md','runs/phase0/GEMINI_REVIEW.md',
                 'runs/mixed64/schedule.json'):
        yield HERE/name
    for name in ('loader.py','varied_owners.py'):
        yield HERE.parent/'curriculum'/name
    for name in ('README.md','GEMINI_REVIEW.md','REPRODUCE.md','results.json','index.html',
                 'features/README.md', 'features/results.json', 'readout/README.md','readout/verification.json',
                 'binding/README.md','binding/results.json'):
        yield RUN/name
    for cell in report.s.cells():
        yield report.s.path(cell)
        yield RUN/'answers'/report.s.path(cell).name
        yield report.s.checkpoint(cell).with_suffix('.json')
    for name in ('tests-lab.log','tests-curriculum.log'):
        path = RUN/name
        if not path.read_text().strip().endswith('OK'):
            raise ValueError('Regression tests incomplete')
        yield path


def build():
    data = json.loads((RUN/'results.json').read_text())
    if ((RUN/'README.md').read_text()!=report.markdown(data)
            or (RUN/'index.html').read_text()!=report.interactive(data)):
        raise ValueError('Regenerate the report first')
    records = {}
    temp = ZIP.with_suffix('.tmp')
    with ZipFile(temp,'w',compression=ZIP_DEFLATED) as out:
        for path in sorted(files()):
            name = path.relative_to(HERE.parent).as_posix()
            if name in records or path.suffix not in ('.json','.html','.log','.py','.md'):
                raise ValueError(name)
            contents = path.read_bytes()
            if b'/' + b'Users/' in contents:
                raise ValueError('Machine-specific path in '+name)
            records[name] = sha256(contents).hexdigest()
            out.writestr(name,contents)
        out.writestr('SHA256SUMS', ''.join(f'{h}  {p}\n' for p,h in records.items()))
    with ZipFile(temp) as check:
        if check.testzip() or any(sha256(check.read(p)).hexdigest()!=h for p,h in records.items()):
            raise ValueError('Zip verification failed')
    temp.replace(ZIP)
    print(ZIP, len(records), 'files', ZIP.stat().st_size, 'bytes')


if __name__ == '__main__':
    build()
