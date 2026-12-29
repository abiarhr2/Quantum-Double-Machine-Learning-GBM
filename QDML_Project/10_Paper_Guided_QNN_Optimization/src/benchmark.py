"""Prespecified, candidate-count-matched MLP-PCA and QNN-PCA search."""
from dataclasses import replace

# Dense around the earlier Exp09 range; includes the historical MLP Adam default.
ADAM_RATES = (
    .0001, .0002, .0003, .0005, .00075, .001, .0015, .002, .0025, .003,
    .004, .005, .006, .0075, .01, .0125, .015, .02, .025, .03, .04, .05,
    .065, .08, .1,
)


def candidates(baseline, variants, families):
    from .common import digest

    baseline = replace(baseline, layerwise=False)
    quantum = [replace(baseline, lr=rate) for rate in ADAM_RATES]
    primary_quantum = {digest(c.as_dict()) for c in quantum}
    quantum.extend(variants(baseline, families))
    if "optimizer" in families:
        quantum.extend(replace(baseline, optimizer="qng", lr=rate)
                       for rate in (.001, .01, .05))
    quantum = list({digest(c.as_dict()): c for c in quantum}.values())
    classical = [dict(lr=rate, mlp_width=32, mlp_alpha=10.) for rate in ADAM_RATES]
    primary_classical = {digest(c) for c in classical}
    # Fixed sequence of native MLP alternatives for the additional QNN candidates.
    extras = [(16, 10., .001), (64, 10., .001), (32, 1., .001),
              (32, .1, .001), (16, 10., .01), (64, 10., .01),
              (32, 1., .01), (32, .1, .01), (16, 1., .005),
              (64, 1., .005), (32, .01, .001), (32, .01, .01)]
    extra_count = len(quantum) - len(classical)
    if extra_count > len(extras):
        raise ValueError("Extend the prespecified matched MLP search space")
    classical.extend(dict(lr=lr, mlp_width=width, mlp_alpha=alpha)
                     for width, alpha, lr in extras[:extra_count])
    return [("candidate", c.as_dict(), digest(c.as_dict()) in primary_quantum) for c in quantum] + [
        ("mlp_pca", c, digest(c) in primary_classical) for c in classical
    ]
