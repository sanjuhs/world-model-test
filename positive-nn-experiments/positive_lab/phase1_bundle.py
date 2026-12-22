"""Package local Phase 1 evidence without weights, corpora, logs of live jobs or process IDs."""
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

from . import phase1_report as report

HERE=Path(__file__).resolve().parent
ROOT=report.ROOT
ARCHIVE=ROOT/'phase1-review.zip'


def files():
    yield from HERE.glob('phase1*.py')
    yield from HERE.glob('test_phase1*.py')
    for name in ('PHASE1.md','PHASE05.md','phase1_view.html','phase0_train.py','phase0_model.py',
                 'phase0_evidence.py','phase0_health.py','phase05_readout.py','phase05_binding.py',
                 'phase05_binding_report.py','phase05_features.py','phase05_score.py',
                 'phase0_binding.py','phase0_binding_errors.py','phase2_qa.py','phase2_train.py',
                 'network.py','progression.py','tied_lm.py','evidence_check.py','examiner.py','qa_exam.py',
                 'context_check.py','long_context.py','social_exam.py','final_exam.py','noun_probe.py',
                 'word_units.py','NOUN_PROBE.md','varied_run.py','controls.py','runs/phase05/README.md',
                 'runs/phase05/GEMINI_REVIEW.md','runs/phase05_review/README.md',
                 'runs/phase05/LEGACY_STATUS.md','runs/phase05/binding/README.md',
                 'runs/phase05_review/check_mass.py','runs/phase05_review/mass.json',
                 'runs/phase05_review/check_food.py','runs/phase05_review/food.json'):
        yield HERE/name
    for file in ('loader.py','varied_owners.py'):
        yield HERE.parent/'curriculum'/file
    for path in ROOT.rglob('*'):
        if path.is_file() and (path.suffix in ('.json','.md','.html') or path.name in
                              ('tests-lab.log','tests-curriculum.log')):
            yield path


def build():
    data=report.read('results.json')
    for file,render in [('README.md',report.markdown),('SAMPLES.md',report.samples),('index.html',report.page)]:
        if (ROOT/file).read_text()!=render(data):
            raise ValueError('Regenerate '+file)
    for file in ('tests-lab.log','tests-curriculum.log'):
        if not (ROOT/file).read_text().strip().endswith('OK'):
            raise ValueError('Incomplete tests')
    for file in ('GEMINI_REVIEW.md','REPRODUCE.md','strict/README.md','binding/README.md',
                 'features/README.md','qa_errors/README.md','features/DOSE.md','qa_errors/MENTIONS.md'):
        if not (ROOT/file).is_file():
            raise ValueError('Missing '+file)
    hashes={}
    tmp=ARCHIVE.with_suffix('.tmp')
    with ZipFile(tmp,'w',compression=ZIP_DEFLATED) as z:
        for path in sorted(files()):
            name=path.relative_to(HERE.parent).as_posix()
            raw=path.read_bytes()
            if b'/' + b'Users/' in raw or name in hashes:
                raise ValueError('Unexpected path '+name)
            hashes[name]=sha256(raw).hexdigest()
            z.writestr(name,raw)
        z.writestr('SHA256SUMS',''.join(f'{v}  {k}\n' for k,v in hashes.items()))
    with ZipFile(tmp) as z:
        if z.testzip() or any(sha256(z.read(k)).hexdigest()!=v for k,v in hashes.items()):
            raise ValueError('Bundle integrity failure')
    tmp.replace(ARCHIVE)
    print(ARCHIVE,len(hashes),'files',ARCHIVE.stat().st_size,'bytes')


if __name__=='__main__':
    build()
