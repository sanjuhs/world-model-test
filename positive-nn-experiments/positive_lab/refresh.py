"""Process saved checkpoints, with mutual exclusion. Never schedules or starts a training run."""
import argparse
import datetime
import fcntl
import json
import subprocess
import sys
import time
from pathlib import Path
from . import report

R=report.R
EXPECTED={'growing64':12,'fixed64':9,'last64':9,'mixed64':9,'tied64':6}


def snapshot():
    return {tag:sorted(p.stem for p in (R/tag).glob('*_s[1-4].json')
                       if p.with_suffix('.pt').is_file()) for tag in EXPECTED}


def run_once():
    state=snapshot()
    counts={tag:sum(s.endswith('_s4') for s in rows) for tag,rows in state.items()}
    print(datetime.datetime.now(),'verified file pairs', {k:len(v) for k,v in state.items()},
          'finals',counts,flush=True)
    failures=[]
    def execute(name,*args):
        with (R/'evaluation.log').open('a') as out:
            print(datetime.datetime.now(),name,*args,file=out,flush=True)
            result=subprocess.run([sys.executable,'-B','-u','-m','positive_lab.'+name,*args],
                cwd=report.P,stdout=out,stderr=subprocess.STDOUT)
            if result.returncode!=0:
                failures.append((name,*args))
                print('Review evaluation.log',name,args,flush=True)
    # Stage diagnostics are entirely on validation or the development set.
    execute('examiner')
    execute('context_check')
    if counts['growing64'] and (report.HERE/'long_context.py').exists():
        execute('long_context')
    for tag in ('growing64','tied64'):
        if counts[tag]:
            execute('social_exam','--tag',tag)
    if counts['growing64']:
        execute('qa_exam','--dev')
    if counts['growing64']==EXPECTED['growing64']:
        # Internally, both commands recheck training metadata and weights before
        # reading the corresponding test examples. Never tune against the scores.
        options=[]
        for tag,n in EXPECTED.items():
            if tag!='growing64' and counts[tag]==n:
                options.extend(['--group',tag])
        execute('final_exam',*options)
        execute('social_exam','--reserved')
        if (report.HERE/'qa_exam.py').exists():
            execute('qa_exam')
    execute('report')
    if failures:
        raise RuntimeError(f'Incomplete evaluation {failures!r}')
    return counts==EXPECTED


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--watch-until',type=int,help='Local pipeline cutoff as Unix seconds')
    args=parser.parse_args()
    R.mkdir(parents=True,exist_ok=True)
    with (R/'.evaluation.lock').open('a') as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            print('A checkpoint evaluator already owns the lock. No duplicate started.')
            return
        previous=None
        while True:
            state=snapshot()
            if state!=previous:
                try:
                    finished=run_once()
                except Exception:
                    if args.watch_until is None:
                        raise
                    import traceback
                    traceback.print_exc()
                    finished=False
                else:
                    previous=state
                if finished:
                    print('All requested checkpoint groups scored',flush=True)
                    return
            if args.watch_until is None or time.time()>=args.watch_until:
                break
            time.sleep(min(360,max(1,args.watch_until-time.time())))
        if args.watch_until:
            report.main()


if __name__=='__main__':
    main()
