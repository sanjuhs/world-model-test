"""Two reference-only readouts for paired singular and plural features."""

import numpy as np


def _pairs(data, name):
    x = np.asarray(data)
    if x.ndim != 3 or x.shape[1] != 2 or not x.shape[0] or not x.shape[2]:
        raise ValueError(f"{name} must have nonempty shape [words, 2, features]")
    if x.dtype.kind not in "fiu" or not np.isfinite(x).all():
        raise ValueError(f"{name} must contain finite real numbers")
    return x.astype(np.float64, copy=False)


def _correct(margins):
    return np.stack((margins[:, 0] > 0, margins[:, 1] < 0), axis=1)


def _report(reference, query):
    if not np.isfinite(reference).all() or not np.isfinite(query).all():
        raise ValueError("nonfinite readout margin")
    ref_ok, ok = _correct(reference), _correct(query)
    pairs = ok.all(axis=1)
    return {
        "hits": int(pairs.sum()),
        "pair": float(pairs.mean()),
        "choice": float(ok.mean()),
        "margins": query.tolist(),
        "reference_pair": float(ref_ok.all(axis=1).mean()),
        "reference_choice": float(ref_ok.mean()),
        "reference_margins": reference.tolist(),
    }


def score(reference, query):
    """Score [word, form, feature] arrays with singular first and plural second.

    Each row of margins follows the two input forms. Positive predicts singular,
    negative predicts plural, and zero fails on either form. The single feature
    uses an oriented displacement from the midpoint. A zero mean difference
    gives it sign zero. The centroid margin is distance to the plural centroid
    minus distance to the singular centroid. Only the reference determines
    either rule. Callers control word disjointness, as inputs carry no IDs.
    """
    with np.errstate(over="raise", invalid="raise"):
        try:
            ref = _pairs(reference, "reference")
            qry = _pairs(query, "query")
            if ref.shape[2] != qry.shape[2]:
                raise ValueError("reference and query feature counts differ")
            singular, plural = ref.mean(axis=0)
            threshold = (singular + plural) / 2
            sign = np.sign(singular - plural)
            oriented = (ref - threshold) * sign
            correct = _correct(oriented)
            pairs = correct.all(axis=1).sum(axis=0)
            choices = correct.sum(axis=(0, 1))
            feature = max(range(len(sign)), key=lambda i: (pairs[i], choices[i], -i))
            test_margin = (qry[:, :, feature] - threshold[feature]) * sign[feature]
            single = _report(oriented[:, :, feature], test_margin)
            single.update(feature=feature, threshold=float(threshold[feature]),
                          sign=int(sign[feature]))

            def centroid_margin(x):
                return (np.linalg.norm(x - plural, axis=2)
                        - np.linalg.norm(x - singular, axis=2))

            centroid = _report(centroid_margin(ref), centroid_margin(qry))
            return {"single": single, "centroid": centroid}
        except FloatingPointError as exc:
            raise ValueError("features exceed the finite readout range") from exc
