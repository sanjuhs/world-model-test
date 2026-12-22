"""Build the local language-model inspector, checking all archived binary choices."""
import argparse
import hashlib
import json
import subprocess

from .build import HERE,encode

DEST=HERE.parents[1]/'LAYER_EXPLORER.html'
PARITY=HERE/'layer_parity.json'
CHECK=HERE/'layer_check.json'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def validate(js,data,expected):
    from . import layer_reference
    checks=(HERE/'layer_check.js').read_text()
    traces=layer_reference.build(data)
    payload=encode([data,expected,traces]).encode()
    out=subprocess.check_output(['node','-e',js+'\n'+checks],input=payload)
    stats=json.loads(out)
    print(stats,flush=True)
    if (stats['examples']!=19_968 or stats['choices_wrong'] or
        stats['trace_cases']<14 or stats['edited_traces']<8 or
        max(stats['logit_error'],stats['normalizer_error'],*stats['max_trace_error'].values())>5e-4):
        raise ValueError('Layer or prediction check failed')
    return stats


def build(check_only=False):
    from . import layer_export
    data,expected=layer_export.build()
    js=(HERE/'layer_engine.js').read_text()
    bundle=encode(data)
    auth={'weights_and_inputs_sha256':sha(bundle.encode()),'expected_sha256':sha(encode(expected).encode()),
          'sources':{f:sha((HERE/f).read_bytes()) for f in
                     ['layer_engine.js','layer_check.js','layer_export.py','layer_reference.py']}}
    previous=json.loads(CHECK.read_text()) if CHECK.is_file() else {}
    if previous.get('inputs')==auth:
        status=previous['checks']
        print('Reusing matching numerical checks',status,flush=True)
    else:
        status=validate(js,data,expected)
        CHECK.write_text(json.dumps(dict(inputs=auth,checks=status),indent=2)+'\n')
    if check_only:
        return
    ui=(HERE/'layer_ui.js').read_text()
    subprocess.run(['node','--check'],input=(js+'\n'+ui).encode(),check=True)
    page=(HERE/'layer_template.html').read_text()
    for key,value in [('__UI__',ui),('__ENGINE__',js),('__BUNDLE__',bundle)]:
        if page.count(key)!=1:
            raise ValueError(key)
        page=page.replace(key,value)
    raw=page.encode()
    tmp=DEST.with_suffix('.pending')
    tmp.write_bytes(raw)
    tmp.replace(DEST)
    PARITY.write_text(json.dumps({**status,'verification_sha256':sha(CHECK.read_bytes()),
                         'file_sha256':sha(raw),'bytes':len(raw)},indent=2)+'\n')
    print(DEST)


def verify():
    saved=json.loads(PARITY.read_text())
    inputs=json.loads(CHECK.read_text())
    if (sha(CHECK.read_bytes())!=saved['verification_sha256'] or
        sha(DEST.read_bytes())!=saved['file_sha256'] or
        any(sha((HERE/f).read_bytes())!=d for f,d in inputs['inputs']['sources'].items()) or
        any(saved[k]!=v for k,v in inputs['checks'].items())):
        raise ValueError('Changed viewer or inputs')
    print('Verified viewer and parity record',saved['examples'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    choices=parser.add_mutually_exclusive_group()
    choices.add_argument('--verify',action='store_true')
    choices.add_argument('--check-only',action='store_true')
    args=parser.parse_args()
    verify() if args.verify else build(args.check_only)
