"""Deterministic benchmark for sec19-ann-recall-latency.

Runs one workload at the chosen scale, prints the current quality and
serialized size and compares both against the acceptance thresholds.
"""

import argparse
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


SCENES = {
    "small": {'corpus': 24, 'dim': 4, 'clusters': 5, 'nq': 12},
    "large": {'corpus': 240, 'dim': 8, 'clusters': 16, 'nq': 24},
}


def run(scale, seed):
    workload = make_workload(seed, **SCENES[scale])
    model = mod.fit(workload["samples"])
    data = mod.serialize(model)
    restored = mod.deserialize(data)
    preds = mod.score(restored, workload["queries"])
    check_preds(preds, workload)
    quality = quality_of(preds, workload["truth"])
    size = len(data)
    passed = quality >= QUALITY_MIN and size <= SIZE_MAX
    print("scale=%-5s quality=%.4f (min %.2f) size=%d bytes (max %d) pass=%s"
          % (scale, quality, QUALITY_MIN, size, SIZE_MAX, passed))
    return passed


def main():
    parser = argparse.ArgumentParser(description="run the deterministic benchmark")
    parser.add_argument("--scale", choices=("small", "large", "both"), default="small")
    parser.add_argument("--seed", type=int, default=19)
    args = parser.parse_args()
    scales = ("small", "large") if args.scale == "both" else (args.scale,)
    results = [run(scale, args.seed) for scale in scales]
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
