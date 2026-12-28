"""Verify the six hosted runs offline, optionally checking original ZIP bytes."""
import argparse
import csv
import gzip
import hashlib
import io
from pathlib import Path
import re
import subprocess
import zipfile

HERE = Path(__file__).resolve().parent
REPO = 'sanjuhs/world-model-test'


def check(condition, message):
    if not condition:
        raise ValueError(message)


def body(name):
    p = HERE / name
    data = p.read_bytes()
    return gzip.decompress(data) if p.suffix == '.gz' else data


def rows(name):
    return list(csv.DictReader(io.StringIO(body(name).decode())))


def compare(label, cloud, local, keys, flags, fields):
    a = rows(cloud)
    b = rows(local)
    check(len(a) == len(b) > 0, label+' row count')
    for left, right in zip(a, b):
        for k in keys + flags:
            check(left[k] == right[k], f'{label} mismatch in {k}')
    print(f'{label}: {len(a)} rows')
    for field, limit in fields.items():
        delta = max(abs(float(x[field])-float(y[field])) for x, y in zip(a,b))
        check(delta <= limit, f'{label} {field} delta {delta}')
        print(f'  maximum absolute difference in {field} = {delta:.7g}')


def check_results():
    compare('Island headers','replay/headers.csv','../rom/headers.csv',
            ['sha256'], ['pass_proxy'],
            {'sleep_uW':1e-7, 'wake95_ns':.01, 'read_min_V':.0001})
    compare('Power delivery','guard/power_delivery.csv','../rom/power_delivery.csv',
            ['sha256'], ['pass_screen', 'stable_by_4ns'],
            {'droop_pct':.005, 'rail_min_V':.0001, 'rail_max_V':.0001})
    compare('Capacity projections','replay/capacity.csv.gz','../rom/capacity.csv',
            ['model_B','active_B','tps','temp_C','groups','sets','parallel','stack',
             'virtual_pF','stagger_regions'], ['pass_proxy','within_raw_rate','within_lead'],
            {'subtotal_W':2e-7})
    compare('Four-phase taps','stripe/results.csv','../phase/results.csv',
            ['sha256'], ['within_20ps'], {'power_mW':.00001,'worst_error_ps':.02})
    array = {x['name']:x for x in rows('../analog/array.csv')}
    local = {x['name']:x for x in rows('../analog/handoff.csv')}
    check(len(array)==27, 'array job count')
    for name in ('tt','ss'):
        check(local[name]['sha256']==array[name]['sha256'], 'array deck mismatch')
        diff = abs(float(local[name]['total_fJ'])-float(array[name]['total_fJ']))
        check(diff < .01, f'{name} array energy delta {diff}')
        print(f'{name.upper()} array energy difference = {diff:.7g} fJ per bit')
    for name,count in [('replay/frame.log',5),('replay/stream.log',10),
                       ('guard/parity.log',5),('guard/stream.log',31), ('stripe/stream.log',41)]:
        lines = body(name).decode().splitlines()
        check(sum(line.startswith('PASS ') for line in lines)==count, name+' test count')
    for name in ('results.csv','stress.csv'):
        compare('Joint '+name,'joint/'+name,'../overlap/'+name,
                ['sha256'],['pass_screen'],{'worst_margin_mV':.004})
    compare('Wider headers','joint/width.csv','../overlap/width.csv',
            ['sha256'],['pass_proxy'],{'sleep_uW':1e-7})
    for line in body('joint/digests.log').decode().splitlines():
        sha,name=line.split('  ',1)
        original='joint/baseline/'+name+'.gz' if name in ['system.csv','split.csv','speculation.csv'] else '../'+name
        check(hashlib.sha256(body(original)).hexdigest()==sha,name+' differs from hosted replay')
    for line in body('audit/digests.log').decode().splitlines():
        sha,name=line.split('  ',1)
        check(hashlib.sha256(body('../'+name)).hexdigest()==sha,name+' differs from audit replay')
    return array


def verify_archive(row, data, array):
    artifact = row['artifact']
    check(len(data)==int(row['zip_bytes']),artifact+' size')
    check(hashlib.sha256(data).hexdigest()==row['zip_sha256'],artifact+' bytes')
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        check(z.testzip() is None, artifact+' ZIP checksum')
        if artifact.startswith('array-'):
            shard = int(artifact.split('-')[1])
            expected = {name for i,name in enumerate(array) if i%14==shard}
            observed = set()
            for filename in z.namelist():
                if filename.endswith('.csv'):
                    one, = csv.DictReader(io.StringIO(z.read(filename).decode()))
                    check(one==array[one['name']],filename+' differs from merged table')
                    observed.add(one['name'])
            check(observed==expected,artifact+' assignments')
        elif artifact=='audit':
            for path in ('model.log','reset.log','digests.log','replay.log'):
                check(z.read(path)==body('audit/'+path),artifact+' '+path)
        elif artifact=='joint':
            for path in ('device.log','inverse.log','digests.log','test.log',
                         'overlap/results.csv','overlap/stress.csv','overlap/width.csv'):
                check(z.read(path)==body('joint/'+Path(path).name),artifact+' '+path)
        elif artifact=='stripe':
            for path in ('stream.log','taps.log','phase/results.csv'):
                check(z.read(path)==body('stripe/'+Path(path).name),artifact+' '+path)
        else:
            for path in ('frame.log','header.log','capacity.log','rom/headers.csv','rom/capacity.csv'):
                dest = 'replay/'+Path(path).name+('.gz' if path=='rom/capacity.csv' else '')
                check(z.read(path)==body(dest),artifact+' '+path)
            paths = ['stream.log']
            if artifact=='guard':
                paths += ['supply.log','parity.log','rom/power_delivery.csv']
            for path in paths:
                check(z.read(path)==body(artifact+'/'+Path(path).name),artifact+' '+path)


def main():
    parser=argparse.ArgumentParser()
    choice=parser.add_mutually_exclusive_group()
    choice.add_argument('--zips',type=Path,help='Folder of original NAME.zip artifacts')
    choice.add_argument('--download',action='store_true',help='Fetch original ZIPs with authenticated gh')
    args=parser.parse_args()
    receipts=rows('receipts.csv')
    expected={'array-'+str(i) for i in range(14)}|{'replay','guard','stripe','joint','audit'}
    check(len(receipts)==19 and {r['artifact'] for r in receipts}==expected,'job inventory')
    for r in receipts:
        check(r['result']=='success' and re.fullmatch('[0-9a-f]{64}',r['zip_sha256']), 'job receipt')
    for line in (HERE/'retained.sha256').read_text().splitlines():
        sha,name=line.split('  ',1)
        check(hashlib.sha256((HERE/name).read_bytes()).hexdigest()==sha,name+' changed')
    array=check_results()
    if args.zips or args.download:
        for r in receipts:
            if args.zips:
                data=(args.zips/(r['artifact']+'.zip')).read_bytes()
            else:
                data=subprocess.check_output(['gh','api',f"repos/{REPO}/actions/artifacts/{r['artifact_id']}/zip"])
            verify_archive(r,data,array)
        print('Verified all 19 original ZIPs and matched their retained results')
    print('Verified archived files, IDs, simulation comparisons and test counts')


if __name__=='__main__':
    main()
