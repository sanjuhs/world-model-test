"""Device selection, runtime configuration, and portable checkpoint helpers."""
from __future__ import annotations

from pathlib import Path
import torch


def resolve_device(spec: str = 'auto') -> torch.device:
    if spec == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    dev = torch.device(spec)
    if dev.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError(f'Requested CUDA device {spec!r}, but torch.cuda.is_available() is False')
    return dev


def configure_runtime(device: torch.device) -> None:
    if device.type == 'cuda':
        torch.set_float32_matmul_precision('high')
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    else:
        torch.set_num_threads(1)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            # Already started inter-op work in this process (e.g., unittest runner).
            pass


def model_device(net: torch.nn.Module) -> torch.device:
    return next(net.parameters()).device


def save_checkpoint(path: Path, meta: dict, net: torch.nn.Module) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cpu_weights = {k: v.detach().cpu() for k, v in net.state_dict().items()}
    torch.save(dict(meta=meta, weights=cpu_weights), path)
