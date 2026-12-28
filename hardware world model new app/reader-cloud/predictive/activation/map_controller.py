"""Remap the unchanged early controller RTL with the same predictive flow."""
from pathlib import Path
import sys

pred = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(pred))
from map import synth

a = pred.parent / 'activation'
files = [a/'storage/compact/compact.v', a/'storage/controller/ring.v', a/'share.v']
Path('compact.v').write_text('\n'.join(f.read_text() for f in files))
synth('compact')
