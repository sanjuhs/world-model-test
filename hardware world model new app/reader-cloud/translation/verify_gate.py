"""Check reconstructed wire words against both clipped predictive TX gate traces."""
from pathlib import Path
import hashlib,re,sys
from cells import HERE,save
from encoded import trace

def inspect(folder,mode):
    words=trace(folder,mode)
    tag=mode+'_138.vcd'
    data=(folder/tag).read_bytes()
    hdr=data.split(b'$scope module sender $end\n',1)[1].split(b'$scope',1)[0]
    pin=re.search(rb'^\$var wire 128 (\S+) tx_data ',hdr,re.M)[1]
    values=re.findall(rb'^b([01xz]+) '+re.escape(pin)+b'$' ,data,re.M)
    x=[int(v,2) for v in values]
    assert x[0]==words[-1] and x[1:]==words
    return dict(pattern=mode,gate_vcd=tag,period=138,words=len(words),
                trace_sha256=hashlib.sha256(b''.join(w.to_bytes(16,'little') for w in x[1:])).hexdigest(),
                mismatches=sum(a!=b for a,b in zip(words,x[1:],strict=True)))

if __name__=='__main__':
    save(HERE/'encoded_gate.csv',[inspect(Path(sys.argv[1]),m) for m in ('random','quantized')])
