"""Run llama-bench on fully populated, untrained matrices. Temporary GGUF only."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import tempfile

import gguf
import numpy as np

HERE = Path(__file__).resolve().parent
DIM, FF, VOCAB, LAYERS = 4096, 14336, 128256, 32


def tensors():
    yield "token_embd.weight", (VOCAB, DIM)
    for layer in range(LAYERS):
        for name, shape in (
            ("attn_norm", (DIM,)), ("attn_q", (DIM, DIM)), ("attn_k", (1024, DIM)),
            ("attn_v", (1024, DIM)), ("attn_output", (DIM, DIM)), ("ffn_norm", (DIM,)),
            ("ffn_up", (FF, DIM)), ("ffn_gate", (FF, DIM)), ("ffn_down", (DIM, FF)),
        ):
            yield f"blk.{layer}.{name}.weight", shape
    yield "output_norm.weight", (DIM,)
    yield "output.weight", (VOCAB, DIM)


def make_file(path):
    out = gguf.GGUFWriter(path, "llama")
    out.add_name("Synthetic 8B")
    out.add_context_length(16384)
    out.add_embedding_length(DIM)
    out.add_block_count(LAYERS)
    out.add_feed_forward_length(FF)
    out.add_head_count(32)
    out.add_head_count_kv(8)
    out.add_rope_dimension_count(128)
    out.add_layer_norm_rms_eps(1e-5)
    out.add_rope_freq_base(500000)
    out.add_vocab_size(VOCAB)
    out.add_tokenizer_model("llama")
    out.add_token_list(["<unk>", "<s>", "</s>"] + [f"word{i}" for i in range(3, VOCAB)])
    out.add_token_types([2, 3, 3] + [1] * (VOCAB - 3))
    out.add_file_type(2)
    for name, shape in tensors():
        if len(shape) == 1:
            out.add_tensor_info(name, shape, np.dtype("float32"), shape[0] * 4)
        else:
            rows, cols = shape
            assert cols % 32 == 0
            packed = (rows, 18 * (cols // 32))
            out.add_tensor_info(name, packed, np.dtype("uint8"), rows * packed[1],
                                gguf.GGMLQuantizationType.Q4_0)
    out.write_header_to_file()
    out.write_kv_data_to_file()
    out.write_ti_data_to_file()
    rng = np.random.default_rng(8992)
    for _, shape in tensors():
        if len(shape) == 1:
            out.write_tensor_data(np.ones(shape, dtype=np.float32))
        else:
            rows, cols = shape
            buf = rng.integers(0, 256, size=(rows * (cols // 32), 18), dtype=np.uint8)
            # Each 18-byte Q4_0 block starts with a little-endian half scale.
            buf[:, :2] = np.array([0.002], dtype="<f2").view("u1")
            out.write_tensor_data(buf)
    out.close()


def run(path, depth, cache, repeats):
    args = ["llama-bench", "-m", str(path), "-p", "0", "-n", "128", "-d", str(depth),
            "-t", "2", "--poll", "0", "-ngl", "99", "-fa", "on", "-ctk", cache, "-ctv", cache,
            "-r", str(repeats), "-o", "json"]
    data = json.loads(subprocess.check_output(args, text=True))[0]
    fields = ("build_commit", "build_number", "gpu_info", "model_size", "model_n_params",
              "n_gen", "n_depth", "type_k", "type_v", "avg_ts", "stddev_ts")
    assert data["model_n_params"] == sum(int(np.prod(x)) for _, x in tensors())
    assert data["n_depth"] == depth and len(data["samples_ns"]) == repeats
    print(cache, depth, data["avg_ts"], data["stddev_ts"], flush=True)
    return [dict(**{f: data[f] for f in fields}, trial=i, ns=t, tps=128e9/t)
            for i, t in enumerate(data["samples_ns"])]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "synthetic.gguf"
        make_file(path)
        rows = []
        for d, kind in [(0,"f16"), (2048,"f16"), (2048,"q8_0")]:
            rows.extend(run(path, d, kind, 1 if args.smoke else 3))
            if args.smoke:
                break
        if not args.smoke:
            with (HERE / "metal.csv").open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
