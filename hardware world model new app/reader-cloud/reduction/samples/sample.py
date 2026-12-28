"""Anonymous HTTP byte ranges only. Never persist model data or signed URLs."""
from pathlib import Path
import concurrent.futures as cf
import csv, datetime, hashlib, json, platform, random, re, subprocess, threading, time
import numpy as np

HERE=Path(__file__).resolve().parent
MODEL='Qwen/Qwen3-8B'
REV='b968826d9c46dd6066d109eabc6255188de91218'
HOST='https://huggingface.co/'
ROOT=HOST+MODEL+'/resolve/'+REV+'/'
SHARDS={f'model-{k:05d}-of-00005.safetensors' for k in range(1,6)}
SEED=661367
N=16
LIMIT=48_000_000
W4=7
MAX_WORKERS=4
BINS=range(30)
TOTAL_FIELDS=('rows','weights','groups','admitted','rejected','local_only','local_failed',
              'sum_sq','quant_err_sq','bounded_err_sq','changed_groups',*(f'span{k}' for k in BINS))


def check(ok,message):
    if not ok:
        raise ValueError(message)


def validate(response,lo,length):
    data,marker,meta=response.rpartition(b'\n#status#')
    check(marker and len(data)<=length,'oversized or missing HTTP response')
    status,sep,content=meta.partition(b':')
    if lo is None:
        check(status==b'200' and sep and data,'metadata unavailable')
        return data,None
    check(status==b'206' and sep and len(data)==length,'server did not deliver an exact range')
    hdr=re.fullmatch(rb'bytes (\d+)-(\d+)/(\d+)',content)
    check(hdr,'Content-Range absent')
    start,end,count=map(int,hdr.groups())
    check(start==lo and end==lo+length-1 and end<count,'Content-Range mismatch')
    return data,count


class Anonymous:
    def __init__(self):
        self.lock=threading.Lock()
        self.calls=self.reserved=self.accepted=self.failures=0

    def get(self,file,lo=None,length=180000):
        if lo is None:
            check(file in ('api','config.json','model.safetensors.index.json'),'metadata only')
        else:
            check(file in SHARDS and lo>=0 and 0<length<=512_000,'invalid range')
        url=HOST+'api/models/'+MODEL+'/revision/'+REV if file=='api' else ROOT+file
        args=['curl','-q','-4','--silent','--fail','--location','--max-redirs','4',
              '--proto','=https','--proto-redir','=https','--connect-timeout','6',
              '--max-time','22','--max-filesize',str(length),
              '--write-out','\n#status#%{http_code}:%header{content-range}']
        if lo is not None:
            args+=['--range',f'{lo}-{lo+length-1}']
        for attempt in range(3):
            with self.lock:
                check(self.reserved+length<=LIMIT,'download budget exhausted')
                self.calls+=1
                self.reserved+=length
            r=subprocess.run(args+[url],capture_output=True)
            if not r.returncode:
                data,total=validate(r.stdout,lo,length)
                with self.lock:
                    self.accepted+=len(data)
                return data,total
            with self.lock:
                self.failures+=1
            if r.returncode not in (6,7,18,22,28,35,52,56,92) or attempt==2:
                raise RuntimeError(f'curl error {r.returncode} for {file}, offset {lo}')
            time.sleep(1+attempt)

    def shard(self,file):
        first,total=self.get(file,0,8)
        n=int.from_bytes(first,'little')
        check(0<n<100000 and n%8==0,'invalid safetensors header length')
        header,count=self.get(file,8,n)
        check(count==total,'inconsistent shard size')
        return file,(json.loads(header),8+n,total)


def design():
    rng=random.Random(SEED)
    for layer in range(36):
        for p,rows,cols in (('q',4096,4096),('k',1024,4096),('v',1024,4096),
                            ('o',4096,4096),('gate',12288,4096),('up',12288,4096),
                            ('down',4096,12288)):
            scope='mlp' if p in ('gate','up','down') else 'self_attn'
            name=f'model.layers.{layer}.{scope}.{p}_proj.weight'
            yield name,layer,p,rows,cols,N*rng.randrange(rows//N)
    for section in range(8):
        per=151936//8
        yield 'lm_head.weight',-1,'head',151936,4096,section*per+N*rng.randrange(per//N)


def plan(index,shards):
    result=[]
    for name,layer,p,rows,cols,start in design():
        file=index[name]
        header,offset,total=shards[file]
        spec=header[name]
        a,b=spec['data_offsets']
        check(spec['dtype']=='BF16' and spec['shape']==[rows,cols],'unexpected tensor')
        check(0<=a<b and b-a==2*rows*cols and offset+b<=total,'bad tensor offsets')
        length=2*N*cols
        first=offset+a+2*start*cols
        check(a+offset<=first and first+length<=offset+b,'outside tensor')
        result.append((layer,p,rows,cols,file,first,length,total))
    return result


def decode(data,width):
    w=(np.frombuffer(data,dtype='<u2').astype(np.uint32)<<16).view(np.float32)
    check(w.size==N*width and np.isfinite(w).all(),'malformed BF16 sample')
    return w.reshape(N,width)


def analyze(w):
    x=w.reshape(len(w),-1,64).astype(np.float64)
    check(np.isfinite(x).all() and x.shape[1]%8==0,'invalid weights or stripe geometry')
    # Compute absmax/7 in float64, round once to binary16 for storage.
    s=(np.max(np.abs(x),axis=2)/W4).astype(np.float16)
    check(np.isfinite(s).all(),'scale overflow')
    raw=s.view(np.uint16)
    e=np.maximum(raw>>10,1).astype(np.int32)
    span=np.ptp(e,axis=1)
    accepted=span<=5
    local=(np.ptp(e.reshape(len(e),-1,8),axis=2)<=5).all(axis=1)
    assert np.all(~accepted|local)
    # Alternative preflight: lift only the smallest exponents to max-5,
    # re-quantize; record the extra weight distortion, not the codes.
    minimum=np.maximum(0,e.max(axis=1,keepdims=True)-5)
    floor=(np.where(minimum<=1,0,minimum).astype(np.uint16)<<10).view(np.float16)
    lifted=np.maximum(s,floor)
    assert np.all(np.ptp(np.maximum(lifted.view(np.uint16)>>10,1),axis=1)<=5)

    def error(scales):
        divisor=scales.astype(np.float64)[:,:,None]
        q=np.clip(np.rint(x/np.where(divisor==0,1,divisor)),-W4,W4).astype(np.int8)
        return float(np.square(x-q*divisor).sum())
    h=np.bincount(span,minlength=len(BINS))
    return dict(rows=len(x),weights=x.size,groups=s.size,admitted=int(accepted.sum()),
                rejected=int((~accepted).sum()),local_only=int((local&~accepted).sum()),
                local_failed=int((~local).sum()),sum_sq=float(np.square(x).sum()),
                quant_err_sq=error(s),bounded_err_sq=error(lifted),
                changed_groups=int((lifted!=s).sum()),**{f'span{k}':int(h[k]) for k in BINS})


def probe(task,connection):
    layer,p,rows,cols,file,first,length,total=task
    data,size=connection.get(file,first,length)
    check(size==total,'shard length changed')
    vals=analyze(decode(data,cols))
    return dict(layer=layer,projection=p,output_dim=rows,input_dim=cols,**vals)


def save(name,records):
    with (HERE/name).open('w',newline='') as f:
        writer=csv.DictWriter(f,records[0].keys(),lineterminator='\n')
        writer.writeheader()
        writer.writerows(records)


def combine(results):
    out=[]
    for layer,p in sorted(set((r['layer'],r['projection']) for r in results)):
        group=[r for r in results if r['layer']==layer and r['projection']==p]
        out.append(dict(layer=layer,projection=p,output_dim=group[0]['output_dim'],
                        input_dim=group[0]['input_dim'],
                        **{k:sum(r[k] for r in group) for k in TOTAL_FIELDS}))
    return out


def run():
    start=time.monotonic()
    utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')
    curl=subprocess.check_output(['curl','-q','--version'],text=True).split()[1]
    check(tuple(map(int,curl.split('.'))) >= (8,4,0),'need curl >=8.4.0')
    net=Anonymous()
    api=json.loads(net.get('api')[0])
    check(api['sha']==REV and api['private']==api['gated']==False and
          api['cardData']['license']=='apache-2.0','revision or access mismatch')
    cfg=json.loads(net.get('config.json',length=10000)[0])
    check([cfg[k] for k in ('num_hidden_layers','hidden_size','intermediate_size','vocab_size')]==
          [36,4096,12288,151936],'config mismatch')
    index=json.loads(net.get('model.safetensors.index.json')[0])['weight_map']
    check(set(index.values())==SHARDS,'unexpected shard names')
    with cf.ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        shards=dict(pool.map(net.shard,sorted(SHARDS)))
        tasks=plan(index,shards)
        weight_bytes=sum(t[-2] for t in tasks)
        check(net.reserved+weight_bytes<LIMIT,'over budget')
        print(f'Sampling {len(tasks)} ranges, {weight_bytes} weight bytes',flush=True)
        records=[]
        for batch in range(0,len(tasks),12):
            futures=[pool.submit(probe,t,net) for t in tasks[batch:batch+12]]
            records.extend(f.result() for f in futures)
            print(f'{len(records)} ranges, {net.accepted} bytes, {net.failures} failed attempts',flush=True)
    aggregate=combine(records)
    save('projections.csv',aggregate)
    save('provenance.csv',[dict(model=MODEL,revision=REV,license='apache-2.0',
        parameters=api['safetensors']['parameters']['BF16'],utc_start=utc,
        elapsed_s=round(time.monotonic()-start,2),python=platform.python_version(),
        numpy=np.__version__,curl=curl,workers=MAX_WORKERS,seed=SEED,cluster_rows=N,
        ranges=len(tasks),weight_bytes=weight_bytes,response_bytes=net.accepted,
        reserved_bytes=net.reserved,http_calls=net.calls,failed_attempts=net.failures,
        plan_sha256=hashlib.sha256(json.dumps(tasks,separators=(',',':')).encode()).hexdigest())])
    print('Rows, fallback rows',sum(r['rows'] for r in aggregate),sum(r['rejected'] for r in aggregate))


if __name__=='__main__':
    run()
