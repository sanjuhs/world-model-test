"""Follow the existing local monitor without extending the life of any training job."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

base=Path(__file__).resolve().parent/'runs'/'phase2'
def run():
    monitor=json.loads((base/'monitor.job.json').read_text())['pid']
    previous=set()
    while True:
        completed={path for path in (base/'fresh').glob('*/*_s[5678].json')}
        if completed!=previous:
            subprocess.run([sys.executable,'-Bu','-m','positive_lab.phase2_patch'],check=True)
            previous=completed
        if len(completed)==36: break
        try: os.kill(monitor,0)
        except ProcessLookupError: break
        time.sleep(90)
if __name__=='__main__': run()
