"""Restore the inputs for the CPU tests, or both full legacy archives with --full."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from fnmatch import fnmatchcase
from hashlib import file_digest, sha256
import json
from pathlib import Path
import subprocess
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parent
ARCHIVES = (
    (
        "https://huggingface.co/datasets/sanjuhs/positive-nn-experiments-corpora/resolve/"
        "6797aa728bf51492dee1d212d53df30ea54d67d1/",
        "datasets_manifest.json",
        "5213769dc859ecde715c870dc65ebc3e6eb95161230b268ae9d9ab1cc553c5bc",
    ),
    (
        "https://huggingface.co/sanjuhs/positive-nn-experiments-checkpoints/resolve/"
        "d5130f1a00e58a382bc1fee917b4163d35b42876/",
        "checkpoints_manifest.json",
        "7aab68bad374bda5f76cc7bb253ba6ea4139d746dc508e0a331cff66df2d52f4",
    ),
)
TEST_INPUTS = (
    "corpus_v1/*",
    "corpus_v2/data/tokenizer.json", "corpus_v2/data/val_*", "corpus_v2/data/train_1.jsonl",
    "positive_lab/runs/b_curriculum/*.pt", "positive_lab/runs/init_control/*.pt",
    "positive_lab/runs/growing64/*_s4.pt", "positive_lab/runs/tied64/*_s4.pt",
    "positive_lab/runs/number_lessons/*.pt", "positive_lab/runs/phase15/binding/*.pt",
    "positive_lab/runs/phase15/lookup/*.pt", "positive_lab/runs/phase15/balanced/*.pt",
)
CURL = ["curl", "-q", "--fail", "--silent", "--show-error", "--location",
        "--proto", "=https", "--retry", "3", "--connect-timeout", "15", "--max-time", "600"]


def entries(full, context=False):
    patterns = TEST_INPUTS + (("positive_lab/runs/mixed64/*_s4.pt",) if context else ())
    for base, manifest, digest in ARCHIVES:
        raw = subprocess.check_output([*CURL, base + manifest])
        if sha256(raw).hexdigest() != digest:
            raise ValueError(f"Checksum mismatch for {manifest}")
        for item in json.loads(raw)["files"]:
            if full or any(fnmatchcase(item["path"], p) for p in patterns):
                yield base, item


def verify(path, item):
    with path.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != item["sha256"]:
            raise ValueError(f"Checksum mismatch for {item['path']}. No existing files were replaced.")


def restore(job):
    base, item = job
    path = ROOT / item["path"]
    if not path.resolve().is_relative_to(ROOT) or path.is_symlink():
        raise ValueError(f"Use a clean checkout without external links for {path}")
    if path.exists():
        verify(path, item)
        return

    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent) as tmp:
        subprocess.run([*CURL, base + item["path"], "--output", tmp.name], check=True)
        source = Path(tmp.name)
        verify(source, item)
        # Publish only verified files. Never overwrite a concurrent local edit.
        path.hardlink_to(source)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="Restore every file in both pinned manifests")
    parser.add_argument("--context", action="store_true", help="Include mixed64 for the 15-checkpoint context audit")
    args = parser.parse_args()
    jobs = list(entries(args.full, args.context))
    size = sum(item["bytes"] for _, item in jobs)
    print(f"Checking {len(jobs)} files ({size / 2**20:.1f} MiB), downloading missing files.", flush=True)
    with ThreadPoolExecutor(max_workers=6) as pool:
        for count, _ in enumerate(pool.map(restore, jobs), 1):
            if count % 25 == 0 or count == len(jobs):
                print(f"Verified {count}/{len(jobs)} files", flush=True)


if __name__ == "__main__":
    main()
