"""Export the intervention and check every dense-start decision before writing."""
import hashlib
import json
import subprocess

from .build import HERE, encode
from . import steer_export

DEST = HERE.parents[1] / "NAME_EXPLORER.html"


def verify(js, data, expected):
    script = r"""
const [pack, expected]=JSON.parse(require("node:fs").readFileSync(0,"utf8"));
const {steer, models}=steeringEngine(pack);
const stats={decisions:0, mismatches:0, max_attention_sum_error:0, per_edit:{},examples:[]};
for(let m=0;m<models.length;m++) {
 for(const [i,row] of pack.pairs.entries()){
  for(const [v,ids] of [row.a,row.b].entries()) {
   for(const [e,edit] of pack.edits.entries()) {
    const out=steer(m,ids,row.target,row.absent,edit);
    const ref=expected[m][e][i][v];
    const diff=Math.abs(1-out.attention.reduce((a,b)=>a+b,0));
    stats.max_attention_sum_error=Math.max(diff,stats.max_attention_sum_error);
    const tensors=[...out.query,...out.add,...out.read,...out.logits,...out.attention];
    if(!tensors.every(Number.isFinite)) throw Error("nonfinite");
    if(models[m].rule==="projected" && Math.min(...tensors)<0) throw Error("negative");
    stats.decisions++;
    if(out.top!==ref){
      stats.mismatches++;
      stats.per_edit[edit]=(stats.per_edit[edit]||0)+1;
      if(stats.examples.length<8)stats.examples.push([m,i,v,edit,out.top,ref]);
    }
   }
  }
 }
}
console.log(JSON.stringify(stats));
"""
    raw = encode([data, expected]).encode()
    status = json.loads(subprocess.check_output(["node", "-e", js + script], input=raw))
    print(status, flush=True)
    if (status["decisions"] != 90_000 or status["mismatches"]
            or status["max_attention_sum_error"] >= 1.e-12):
        raise ValueError("Prediction disagreement or invalid attention")
    return status


def build():
    data, expected = steer_export.build()
    js = "\n".join((HERE/name).read_text() for name in ("engine.js","steer_engine.js"))
    status = verify(js, data, expected)
    ui = (HERE/"steer_ui.js").read_text()
    subprocess.run(["node","--check"], input=(js + "\n" + ui).encode(), check=True)
    html = (HERE/"steer_template.html").read_text()
    for key, value in (("__BUNDLE__",encode(data)),("__ENGINE__",js),("__UI__",ui)):
        if html.count(key) != 1:
            raise ValueError("Unexpected template marker " + key)
        html = html.replace(key, value)
    encoded = html.encode()
    if len(encoded) >= 1_000_000:
        raise ValueError("Check bundle size")
    status["bytes"] = len(encoded)
    status["file_sha256"] = hashlib.sha256(encoded).hexdigest()
    DEST.write_bytes(encoded)
    (HERE/"steer_parity.json").write_text(json.dumps(status,indent=2)+"\n")
    print(DEST)


if __name__ == "__main__":
    build()
