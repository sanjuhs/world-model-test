"""Verify and package Phase 1.5 evidence. No optimizer or model files."""
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import re

from . import phase15_view as view, phase15_score_report as report

HERE=Path(__file__).resolve().parent
OUT=view.ROOT
ZIP=OUT/'phase15-review.zip'


def files():
    yield from HERE.glob('phase15*.py')
    yield from HERE.glob('test_phase15*.py')
    for name in ['PHASE15.md','phase15_view.html','phase1_train.py','phase1_score.py','phase1_compare.py',
                 'phase1_mentions.py','phase1_qa_errors.py','phase0_model.py','phase2_qa.py','phase05_binding.py',
                 'phase05_binding_report.py','PHASE1.md','runs/phase1/README.md','runs/phase1/GEMINI_REVIEW.md']:
        yield HERE/name
    for p in OUT.rglob('*'):
        if p.suffix in ('.json','.md','.html') or p.name in ('tests-lab.log','tests-curriculum.log','replay.log'):
            yield p


def build():
    doc=report.assemble()
    if (doc!=json.loads((OUT/'language.json').read_text()) or
            report.markdown(doc)!=(OUT/'LANGUAGE.md').read_text() or
            view.render(view.payload())!=(OUT/'index.html').read_text()):
        raise ValueError('Stale comparison or viewer')
    for arm in view.ARMS:
        rec=next(r for r in doc['rows'] if r['arm']==arm)
        for probe in ['fit','names']:
            if json.loads((OUT/f'checks/{probe}_{arm}.json').read_text())['sha256']!=rec['sha256']:
                raise ValueError(probe)
        if json.loads((OUT/'checks/speaker.json').read_text())['rows'][arm]['sha256']!=rec['sha256']:
            raise ValueError(arm)
    for log in ['tests-lab.log','tests-curriculum.log']:
        if not (OUT/log).read_text().strip().endswith('OK'):
            raise ValueError(log)
    for model in ('depth_2','depth_8','copy'):
        rec=json.loads((OUT/'balanced'/f'{model}.json').read_text())
        if rec['sha256']!=view.t.digest(OUT/'balanced'/f'{model}.pt'):
            raise ValueError('Stale balanced fit')
    wording=json.loads((OUT/'balanced/wording.json').read_text())
    if wording['code']!=view.t.digest(HERE/'phase15_wording.py') or wording['copy_sha256']!=rec['sha256']:
        raise ValueError('Mismatched rewording')
    required=['README.md','GEMINI_REVIEW.md','REPRODUCE.md','checks/CLIPPING.md','checks/FIT.md',
              'audit/TRANSFER.md','audit/README.md','binding/README.md','lookup/README.md',
              'checks/NAMES.md','checks/SPEAKER.md','checks/OUTPUTS.md','balanced/README.md']
    selected=set(files())
    for name in required:
        source=OUT/name
        for url in re.findall(r'\]\(([^)\s]+)\)',source.read_text()):
            dest=(source.parent/url.split('#')[0]).resolve()
            if dest not in selected:
                raise ValueError((name,url))
    hashes={}
    tmp=ZIP.with_suffix('.tmp')
    with ZipFile(tmp,'w',compression=ZIP_DEFLATED) as z:
        for p in sorted(selected):
            raw=p.read_bytes()
            key=p.relative_to(HERE.parent).as_posix()
            if b'/' + b'Users/' in raw or p.name.endswith('.pt'):
                raise ValueError(key)
            hashes[key]=sha256(raw).hexdigest()
            z.writestr(key,raw)
        z.writestr('SHA256SUMS',''.join(f'{s}  {name}\n' for name,s in hashes.items()))
    with ZipFile(tmp) as z:
        if z.testzip() or any(sha256(z.read(k)).hexdigest()!=v for k,v in hashes.items()):
            raise ValueError('Archive integrity')
    tmp.replace(ZIP)
    print(ZIP,len(hashes),ZIP.stat().st_size)


if __name__=='__main__':
    build()
