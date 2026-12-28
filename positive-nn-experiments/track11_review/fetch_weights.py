"""Download only the six public checkpoints used in this review. No executable code is fetched."""
from pathlib import Path
import hashlib
import json
import subprocess
import tempfile
import argparse

base = ("https://huggingface.co/sanjuhs/positive-nn-experiments-checkpoints/resolve/"
        "d5130f1a00e58a382bc1fee917b4163d35b42876/track11/checkpoints_50m/")


def verify(path, digest):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError(f"Unexpected checksum for {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, required=True)
    dest = parser.parse_args().weights
    dest.mkdir(parents=True, exist_ok=True)
    for name, digest in json.loads(Path(__file__).with_name("weights.json").read_text()).items():
        path = dest / (name + ".pt")
        if path.is_symlink():
            raise ValueError(f"Refusing symlink: {path}")
        if path.exists():
            verify(path, digest)
        else:
            with tempfile.TemporaryDirectory(dir=dest) as tmp:
                output = Path(tmp) / path.name
                subprocess.run(["curl", "-q", "--fail", "--location", "--proto", "=https", "--retry", "2", "--output", str(output),
                                base + path.name], check=True)
                verify(output, digest)
                path.hardlink_to(output)
        print("Verified", path.name)


if __name__ == "__main__":
    main()
