"""Verify structure, constraints, causality and a training gradient on all six published checkpoints."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from paired_eval import OUT, model, read_tokens


def main():
    if not __debug__:
        raise RuntimeError("These checks require assertions enabled")
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    tokens = torch.from_numpy(read_tokens(args.inputs / "train_general_edu.bin")[0][:513].astype(np.int64))
    x = tokens[:-1][None, :]
    y = tokens[1:]
    records = {}
    for name, digest in json.loads((OUT/"weights.json").read_text()).items():
        net = model(args.weights/(name+".pt"), digest)
        with torch.inference_mode():
            states, hs = net.encode_partial(x, return_h=True)
            logits = net.logits(states[-1])
            assert logits.isfinite().all()
            if net.strict:
                assert logits.min() >= 0 and all(z.min() >= 0 for z in states+hs)
            other = x.clone()
            other[:, 400:] = (other[:, 400:] + 17) % net.vocab
            delta = float((net(other)[:, :400] - logits[:, :400]).abs().max())
            assert delta < 1e-4
        net.train()
        logits = net(x)
        loss = F.cross_entropy(logits[0], y)
        loss.backward()
        grads = [v.grad for v in net.parameters() if v.grad is not None]
        if not grads or not all(g.isfinite().all() for g in grads):
            raise ValueError(f"Invalid gradients: {name}")
        row = dict(parameters=sum(v.numel() for v in net.parameters()), strict=net.strict,
                   gradient_tensors=len(grads), train_window_ce=loss.item(), prefix_max_abs_change=delta)
        if net.strict:
            gates = torch.cat([l.mlp_gate.detach() for l in net.layers])
            cap = net.layers[0].gate_max
            row.update(gates=gates.numel(), maximum=cap, at_max=int((gates==cap).sum()),
                       within_one_percent=int((gates>=cap*0.99).sum()),
                       within_point_zero_one=int((gates>=cap-0.01).sum()))
        records[name] = row
        print(name, row, flush=True)
        del net, logits, grads, loss
    with args.output.open("x") as f:
        json.dump(records, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
