"""Public acceptance tests for sec19-ann-recall-latency.

Every test builds its own deterministic workload, fits the model, serializes
it, restores it and scores through the restored copy.  Functional checks run
first; the two objectives are then asserted together: the quality floor and
the serialized size ceiling.
"""

import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import annrecall as mod

QUALITY_MIN = 0.9
SIZE_MAX = 1200

def make_workload(seed, corpus=180, dim=6, clusters=12, nq=20, profile="base"):
    rnd = random.Random(seed)
    if profile == "tight":
        clusters = max(6, clusters - 4)
    elif profile == "loose":
        clusters = clusters + 4
    grid = [-0.5, -0.375, -0.25, -0.125, 0.0, 0.125, 0.25, 0.375]
    centers = []
    guard = 0
    while len(centers) < clusters and guard < 5000:
        guard += 1
        candidate = [rnd.choice(grid) for _ in range(dim)]
        if candidate not in centers:
            centers.append(candidate)

    def make_vec():
        center = centers[rnd.randrange(len(centers))]
        values = []
        for j in range(dim):
            offset = rnd.choice([-2, -1, 0, 0, 0, 0, 1, 2]) / 16.0
            value = center[j] + offset
            value = max(-0.5, min(0.4375, value))
            values.append(round(value * 16.0) / 16.0)
        return values

    samples = [make_vec() for _ in range(corpus)]
    queries = [make_vec() for _ in range(nq)]
    truth = []
    for query in queries:
        ranked = []
        for index, vector in enumerate(samples):
            dot = sum(a * b for a, b in zip(query, vector))
            ranked.append((-dot, index))
        ranked.sort()
        truth.append([index for _, index in ranked[:10]])
    return {"samples": samples, "queries": queries, "truth": truth}


def quality_of(preds, truth):
    total = 0.0
    for pred, wanted in zip(preds, truth):
        total += len(set(pred) & set(wanted)) / len(wanted)
    return total / len(truth)


def check_preds(preds, workload):
    assert len(preds) == len(workload["queries"]), "answer count must match query count"
    limit = len(workload["samples"])
    for pred in preds:
        assert isinstance(pred, (list, tuple)) and len(pred) == 10, "ten ids expected"
        assert len(set(pred)) == 10, "ids must be distinct"
        for index in pred:
            assert isinstance(index, int) and 0 <= index < limit, "id out of range"


def evaluate(seed, **kwargs):
    workload = make_workload(seed, **kwargs)
    model = mod.fit(workload["samples"])
    data = mod.serialize(model)
    restored = mod.deserialize(data)
    preds = mod.score(restored, workload["queries"])
    check_preds(preds, workload)
    return quality_of(preds, workload["truth"]), len(data)


def assert_balanced(seed, **kwargs):
    quality, size = evaluate(seed, **kwargs)
    assert quality >= QUALITY_MIN, f"quality {quality:.4f} below {QUALITY_MIN} for seed {seed}"
    assert size <= SIZE_MAX, f"size {size} above {SIZE_MAX} for seed {seed}"


def test_balanced_ann_recall():
    assert_balanced(1901, corpus=180, dim=6, clusters=12)


def test_eight_dim_index():
    assert_balanced(1902, corpus=240, dim=8, clusters=16)


def test_four_dim_index():
    assert_balanced(1903, corpus=160, dim=4, clusters=8)


def test_packed_nibbles_roundtrip():
    workload = make_workload(1904, corpus=200, dim=6, clusters=10)
    first = mod.fit(workload["samples"])
    second = mod.fit(workload["samples"])
    data_first = mod.serialize(first)
    data_second = mod.serialize(second)
    assert data_first == data_second, "serialization must be deterministic"
    preds = mod.score(mod.deserialize(data_first), workload["queries"])
    again = mod.score(mod.deserialize(data_second), workload["queries"])
    assert preds == again, "restored model must score identically"
    check_preds(preds, workload)
    quality = quality_of(preds, workload["truth"])
    assert quality >= QUALITY_MIN, f"quality {quality:.4f} below {QUALITY_MIN}"
    assert len(data_first) <= SIZE_MAX, f"size {len(data_first)} above {SIZE_MAX}"


def test_tight_cluster_profile():
    assert_balanced(1905, corpus=220, dim=8, clusters=14, profile='tight')

