"""Atomic, weights-only-loadable Track 11 checkpoints at optimizer boundaries."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import random
import sys
from tempfile import NamedTemporaryFile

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


def load_resume(path: Path, config: dict, net: torch.nn.Module, optimizer: torch.optim.Optimizer,
                scaler: torch.amp.GradScaler, sampler: random.Random) -> dict:
    saved = torch.load(path, map_location='cpu', weights_only=True)
    if saved.get('version') != 1 or 'progress' not in saved:
        raise ValueError('Resume requires a Track 11 .resume.pt snapshot with optimizer state')
    if saved.get('config') != config:
        raise ValueError('Resume configuration, runtime, source code or corpus identity differs')
    progress = saved['progress']
    if not 0 < progress['step'] < config['steps']:
        raise ValueError('Invalid resume step')
    net.load_state_dict(saved['weights'])
    optimizer.load_state_dict(saved['optimizer'])
    scaler.load_state_dict(saved['scaler'])
    sampler.setstate(saved['rng']['sampler'])
    torch.set_rng_state(saved['rng']['torch'])
    device = next(net.parameters()).device
    if device.type == 'cuda':
        torch.cuda.set_rng_state(saved['rng']['device'], device)
    elif device.type == 'mps':
        torch.mps.set_rng_state(saved['rng']['device'])
    return progress
