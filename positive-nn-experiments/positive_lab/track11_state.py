"""Atomic, weights-only-loadable Track 11 checkpoints at optimizer boundaries."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import random
import sys
from tempfile import NamedTemporaryFile
import warnings

import torch


def runtime_identity(device: torch.device) -> dict:
    sources = ('track11_train.py', 'track11_state.py', 'track11_real_arch.py', 'cleanrail_v2_kernels.py')
    return dict(
        device=device.type,
        gpu=torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
        torch=str(torch.__version__),
        python=list(sys.version_info[:2]),
        source_sha256={f: hashlib.sha256(Path(__file__).with_name(f).read_bytes()).hexdigest() for f in sources},
    )


def atomic_save(path: Path, payload: dict, *, replace: bool = False) -> None:
    """Only the rolling restart file may replace a prior snapshot."""
    with NamedTemporaryFile(dir=path.parent, suffix='.part', delete=False) as stream:
        temp = Path(stream.name)
        try:
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
            if replace:
                temp.replace(path)
            else:
                path.hardlink_to(temp)
        finally:
            temp.unlink(missing_ok=True)


def save_weights(path: Path, meta: dict, net: torch.nn.Module) -> None:
    weights = {name: value.detach().cpu() for name, value in net.state_dict().items()}
    atomic_save(path, dict(meta=meta, weights=weights))


def save_resume(path: Path, config: dict, net: torch.nn.Module, optimizer: torch.optim.Optimizer,
                scaler: torch.amp.GradScaler, sampler: random.Random, progress: dict) -> None:
    device = next(net.parameters()).device
    rng = dict(sampler=sampler.getstate(), torch=torch.get_rng_state())
    if device.type == 'cuda':
        rng['device'] = torch.cuda.get_rng_state(device)
    elif device.type == 'mps':
        rng['device'] = torch.mps.get_rng_state()
    atomic_save(path, dict(
        version=1, config=config, progress=progress, rng=rng, weights=net.state_dict(),
        optimizer=optimizer.state_dict(), scaler=scaler.state_dict(),
    ), replace=True)


def _gpu_change(previous: dict, current: dict, step: int) -> dict | None:
    """Allow only a named CUDA device change and its automatic AMP selection."""
    src, dst = previous.get('runtime', {}), current['runtime']
    if (src.get('device') != 'cuda' or dst['device'] != 'cuda'
            or not src.get('gpu') or not dst['gpu'] or src['gpu'] == dst['gpu']):
        return None
    # The historical 'bf16' config key means AMP enabled, including FP16 on T4.
    dtypes = ('torch.float16', 'torch.bfloat16') if current['bf16'] else ('torch.float32',)
    if previous.get('amp_dtype') not in dtypes or current['amp_dtype'] not in dtypes:
        return None
    expected = {**src, 'gpu': dst['gpu']}
    change = dict(step=step, from_gpu=src['gpu'], to_gpu=dst['gpu'],
                  from_dtype=previous['amp_dtype'], to_dtype=current['amp_dtype'])
    if src.get('source_sha256') != dst['source_sha256']:
        # Adding this flag changes two hashed files. Pin both ends of the
        # upgrade so future trainer edits cannot inherit this exception.
        path = Path(__file__).with_name('track11_resume_compat.json')
        if not path.is_file():
            return None
        upgrade = json.loads(path.read_text())
        if src.get('source_sha256') != upgrade['before'] or dst['source_sha256'] != upgrade['after']:
            return None
        expected['source_sha256'] = dst['source_sha256']
        change['from_source_sha256'] = src['source_sha256']
    if {**previous, 'runtime': expected, 'amp_dtype': current['amp_dtype']} != current:
        return None
    return change


def load_resume(path: Path, config: dict, net: torch.nn.Module, optimizer: torch.optim.Optimizer,
                scaler: torch.amp.GradScaler, sampler: random.Random, *,
                allow_gpu_change: bool = False) -> dict:
    saved = torch.load(path, map_location='cpu', weights_only=True)
    if saved.get('version') != 1 or 'progress' not in saved:
        raise ValueError('Resume requires a Track 11 .resume.pt snapshot with optimizer state')
    progress = saved['progress']
    if not 0 < progress['step'] < config['steps']:
        raise ValueError('Invalid resume step')
    change = None
    if saved.get('config') != config:
        if allow_gpu_change and saved.get('config'):
            change = _gpu_change(saved['config'], config, progress['step'])
        if change is None:
            raise ValueError('Resume configuration, runtime, source code or corpus identity differs')
        if 'device' not in saved.get('rng', {}):
            raise ValueError('GPU resume requires CUDA RNG state')
        source_scaler = saved.get('scaler')
        if not isinstance(source_scaler, dict) or bool(source_scaler) != (change['from_dtype'] == 'torch.float16'):
            raise ValueError('Checkpoint scaler state does not match the source precision')
        if scaler.is_enabled() != (change['to_dtype'] == 'torch.float16'):
            raise ValueError('GradScaler does not match the destination precision')
        change['scaler'] = 'disabled'
        if scaler.is_enabled():
            change['scaler'] = 'restored' if source_scaler else 'fresh'
    net.load_state_dict(saved['weights'])
    optimizer.load_state_dict(saved['optimizer'])
    # BF16 has no scale. Keep the newly constructed FP16 scaler on BF16 -> FP16.
    if change is None or change['scaler'] == 'restored':
        scaler.load_state_dict(saved['scaler'])
    sampler.setstate(saved['rng']['sampler'])
    torch.set_rng_state(saved['rng']['torch'])
    device = next(net.parameters()).device
    if device.type == 'cuda':
        torch.cuda.set_rng_state(saved['rng']['device'], device)
    elif device.type == 'mps':
        torch.mps.set_rng_state(saved['rng']['device'])
    if change is not None:
        progress.setdefault('gpu_changes', []).append(change)
        warnings.warn(
            f"GPU change after step {change['step']}: {change['from_gpu']} ({change['from_dtype']}) "
            f"-> {change['to_gpu']} ({change['to_dtype']}), scaler {change['scaler']}. "
            "Training may diverge numerically from an uninterrupted run.",
            RuntimeWarning, stacklevel=2,
        )
    return progress
