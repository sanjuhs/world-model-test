"""Build a standalone, offline model inspector with JS/Torch parity checks."""
import hashlib
import json
from pathlib import Path
import subprocess
from . import export

HERE=Path(__file__).resolve().parent
DEST=HERE.parents[1]/'WORD_EXPLORER.html'


def encode(data):
    return json.dumps(data,separators=(',',':'),allow_nan=False).replace('<',r'\u003c')


def compare(js,bundle):
    verify=r"""
const fs=require("node:fs");
const [payload, rows]=JSON.parse(fs.readFileSync(0,"utf8"));
const {predict}=memoryEngine(payload);
const result={tests:rows.length,disagreements:0,logits:0,attention:0,read:0};
for(const [model,ids,mask,logits,attention,read] of rows){
  const y=predict(model,ids,mask);
  if(y.top!==logits.indexOf(Math.max(...logits)))result.disagreements++;
  for(const [key,vals] of Object.entries({logits,attention,read})){
    if(y[key].length!==vals.length)throw Error(key);
    for(const [i,v] of vals.entries()){
      const error=Math.abs(v-y[key][i]);
      if(!Number.isFinite(error))throw Error("not finite");
      result[key]=Math.max(result[key],error);
    }
  }
}
console.log(JSON.stringify(result));
"""
    raw=encode([bundle,list(export.generate_tests(bundle))]).encode()
    stats=json.loads(subprocess.check_output(['node','-e',js+verify],input=raw))
    print(stats,flush=True)
    if not (stats['tests']==7500 and stats['disagreements']==0 and
            max(stats['logits'],stats['attention'],stats['read'])<1.e-4):
        raise ValueError('Browser implementation diverged from the saved models')
    return stats


def build():
    data=export.build()
    js=(HERE/'engine.js').read_text()
    ui=(HERE/'interface.js').read_text()
    subprocess.run(['node','--check'],input=(js+ui).encode(),check=True)
    stats=compare(js,data)
    html=(HERE/'template.html').read_text()
    for key,value in [('__BUNDLE__',encode(data)),('__ENGINE__',js),('__UI__',ui)]:
        assert html.count(key)==1
        html=html.replace(key,value)
    encoded=html.encode()
    assert len(encoded)<1_000_000
    stats['file_sha256']=hashlib.sha256(encoded).hexdigest()
    stats['bytes']=len(encoded)
    DEST.write_bytes(encoded)
    (HERE/'parity.json').write_text(json.dumps(stats,indent=2)+'\n')
    print(DEST)


if __name__=='__main__':
    build()
