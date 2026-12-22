"""Read-only PyTorch traces for checking the offline B language-model viewer."""

import torch

from .. import lesson_eval, number_lessons
from ..agreement_eval import require
from ..network import rms


SEEDS = (101, 202, 303)
# One paired before/after example per seed. Each edit reuses its clean prompt.
EXAMPLES = ((0, 0, 0), (45, 20, 1), (63, 25, 0))
POSITIONS = (0, 1, 2, 3, 4, 5, 2, 5)
SCALES = (0, 2, 2, 0, 0, 2, 2, 0)


def _trace(net, index, ids, native, edit=None):
    states, traces = native
    x = rms(net.embedding[ids])
    layers = []
    for depth, block in enumerate(net.layers):
        mask = None
        if edit is not None and depth == edit["layer"]:
            mask = torch.ones_like(traces[depth][0])
            mask[0, edit["position"], edit["unit"]] = edit["scale"]
        x, (h, attention, _, _, _, z) = block(x, ablate=mask)
        logits = net.logits(x[:, -1])
        if edit is None:
            require(torch.equal(x, states[depth]), "State differs from native encode")
            for value, slot in ((h, 0), (attention, 1), (z, 5)):
                require(torch.equal(value, traces[depth][slot]), "Trace differs from native encode")
        elif mask is not None:
            require(torch.equal(h, traces[depth][0] * mask), "Incorrect activation intervention")
        tensors = dict(h=h, attention=attention, state=x, z=z, logits=logits)
        require(all(torch.isfinite(v).all() for v in tensors.values()), "Nonfinite viewer trace")
        layers.append({name: v[0].tolist() for name, v in tensors.items()})
    if edit is None:
        # The native forward projects all six positions together. Its GEMM may
        # round a little differently from the one-row exit readout.
        torch.testing.assert_close(logits, net(ids)[:, -1], rtol=1e-5, atol=2e-5)
    return dict(model=index, ids=ids[0].tolist(), edit=edit, layers=layers)


@torch.no_grad()
def build(pack):
    """Return six clean and eight edited traces without reading exported weights."""
    order = [(seed, period) for seed in SEEDS for period in ("before", "after")]
    require([(m["seed"], m["period"]) for m in pack["models"]] == order,
            "Expected B models ordered by seed, then before/after")
    grid = torch.as_tensor(pack["prompts"])
    require(grid.shape == (64, 26, 2, 6) and not grid.is_floating_point()
            and grid.min() >= 0 and grid.max() < 4096, "Unexpected prompt grid")
    _, _, records = lesson_eval.inputs()
    cohort = number_lessons.inputs()
    starts = {r["seed"]: r for r in records if r["arm"] == "B" and r["trained"]}
    clean, edits = [], [None] * 8
    for i, seed in enumerate(SEEDS):
        ids = grid[EXAMPLES[i]].long().reshape(1, 6)
        models = lesson_eval.start_and_finish(starts[seed], cohort)
        for j, net in enumerate(models):
            index = 2 * i + j
            require(net.kind == "B" and not net.training and len(net.layers) == 8
                    and torch.all(net.gain == 1), "Expected frozen full-depth B")
            native = net.encode(ids)
            clean.append(_trace(net, index, ids, native))
            for depth in range(index, 8, 6):
                pos = POSITIONS[depth]
                h = native[1][depth][0][0, pos]
                require(h.shape == (128,) and h.max() > 1e-5, "No active unit to edit")
                edit = dict(layer=depth, position=pos, unit=int(h.argmax()), scale=SCALES[depth])
                edits[depth] = _trace(net, index, ids, native, edit)
    return clean + edits
