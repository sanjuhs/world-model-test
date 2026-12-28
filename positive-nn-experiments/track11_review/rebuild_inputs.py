"""Reconstruct the seven paired-review inputs without distributing source text.

Run from positive-nn-experiments with the project requirements, pyarrow and curl.
Only reads the first 108,000 FineWeb-Edu sample rows. Never emits test data.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from curriculum.real_corpus import _classify_edu, _doc_split

SOURCE = (
    "https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/resolve/"
    "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9/sample/10BT/000_00000.parquet"
)
# Half-open byte ranges for this revision: through the text column of row group
# 107, then the Parquet metadata and trailer. No other columns are read.
RANGES = (
    (0, 321467598, "815d1b405e7d416233dd5564b8e9c4a0df1b5e1e284c0e775057c9a3f67bdfaf"),
    (2149792749, 2152819114, "a568b603db76be7d6a0d3b01dd014ebc185a617149b749821f16dbe0f418d86b"),
)
BPE_SHA256 = "2a58281b36a296fc40d55062cedf9ec2a973e4f4c1b3e5e4c82cfbe198e84ced"
# These are review prefix lengths in documents, not full training shard sizes.
DOCS = {
    "train_general_edu": 160, "train_domain_medicine": 160, "train_domain_aerospace": 151,
    "val_general_edu": 1338, "val_domain_medicine": 291, "val_domain_aerospace": 31,
    "val_domain_astrophysics": 21,
}


def verify(path: Path, expected: str) -> None:
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"SHA-256 mismatch for {path}")


def download(source: Path) -> None:
    """Make a sparse, temporary Parquet file from two checksummed HTTP ranges."""
    part = source.with_suffix(".part")
    with source.open("xb") as dest:
        for start, stop, digest in RANGES:
            subprocess.run([
                "curl", "-q", "--fail", "--location", "--proto", "=https", "--retry", "3",
                "--connect-timeout", "15", "--max-time", "600", "--max-filesize", str(stop - start),
                "--range", f"{start}-{stop-1}", "--output", str(part), SOURCE,
            ], check=True)
            verify(part, digest)
            dest.seek(start)
            with part.open("rb") as stream:
                shutil.copyfileobj(stream, dest)
            part.unlink()


def reconstruct(parquet, tokenizer: Tokenizer, directory: Path) -> None:
    eos = tokenizer.token_to_id("<|eos|>")
    remaining = DOCS.copy()
    for batch in parquet.iter_batches(batch_size=1000, row_groups=range(108), columns=["text"]):
        # Stop doing expensive topic classification for completed splits.
        wanted = {key.split("_", 1)[0] for key, n in remaining.items() if n}
        selected = {}
        for raw in batch.column(0).to_pylist():
            text = (raw or "").strip()
            if len(text) < 200:
                continue
            split = _doc_split(text)
            if split not in wanted:
                continue
            key = f"{split}_{_classify_edu(text)}"
            if remaining.get(key):
                selected.setdefault(key, []).append(text)
        for key, texts in selected.items():
            with (directory / f"{key}.bin").open("ab") as target:
                for row in tokenizer.encode_batch(texts):
                    ids = row.ids
                    if len(ids) < 16:
                        continue
                    target.write(np.asarray([*ids, eos], dtype="<u2").tobytes())
                    remaining[key] -= 1
                    if remaining[key] == 0:
                        break
    if any(remaining.values()):
        raise ValueError(f"Missing review documents: {remaining}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Local directory for the seven .bin files")
    args = parser.parse_args()
    expected = json.loads((HERE / "gating_results.json").read_text())["inputs"]
    names = [f"{name}.bin" for name in DOCS]
    if set(names) != set(expected):
        raise ValueError("Unexpected review input inventory")
    args.output.mkdir(parents=True, exist_ok=True)
    missing = []
    for name in names:
        path = args.output / name
        if path.exists():
            verify(path, expected[name]["sha256"])
        else:
            missing.append(name)
    if missing:
        try:
            import pyarrow.parquet as pq
        except ImportError as error:
            raise SystemExit("Install PyArrow with python -m pip install pyarrow") from error

        tokenizer = HERE / "tokenizer_32k.json"
        verify(tokenizer, BPE_SHA256)
        with tempfile.TemporaryDirectory(dir=args.output) as tmp:
            directory = Path(tmp)
            source = directory / "fineweb.parquet"
            download(source)
            with pq.ParquetFile(source) as parquet:
                reconstruct(parquet, Tokenizer.from_file(str(tokenizer)), directory)
            for name in names:
                verify(directory / name, expected[name]["sha256"])
            for name in missing:
                (args.output / name).hardlink_to(directory / name)
    print(f"Verified {len(names)} review inputs in {args.output}")


if __name__ == "__main__":
    main()
