"""Find joint coverage gaps and propose which episodes to record next.

``store.py verify`` checks each object and light on its own grid. A dataset can
fill every one of those cells and still miss a combination, such as "blue cup
on the left AND cups far apart". This script checks every pair of factors:

1. Factors: x and y of each object, the distance between each pair of objects,
   and the light's intensity and color temperature.
2. Expected share of a cell: how often a start drawn uniformly from the spec's
   ranges (objects at least --min-distance apart) falls in it.
3. Density of a cell: share of demonstrations / expected share. Below
   --min-density the cell is under-represented.
4. With --rollout: the failure rate of the cell, and its priority = expected
   share x smoothed failure rate = the share of all runs expected to start
   there and fail. The p value (one-sided Fisher exact, runs inside against
   outside) is corrected for the number of cells tested (Benjamini-Hochberg q).

The cells are screened on the same runs that rank them, so confirm a gap on
rollouts with another seed before drawing conclusions.

    python scripts/find_gaps.py --dataset datasets/luikdb/cup-stacking-v3 \\
        --spec my_specs/object_pose.ttl my_specs/image_augmentation.ttl \\
        --rollout outputs/rollout/<run>.jsonl --propose 60 --output outputs/gaps.json
"""

from __future__ import annotations

import argparse
import json
import math
from itertools import combinations
from pathlib import Path

import numpy as np
from data_verification.dataset import (
    LIGHTING_KEY_PREFIX,
    LIGHTING_NAMES,
    read_first_frame_vectors,
    read_initial_placements,
)
from data_verification.graph import CP
from data_verification.rollout_log import read_rollout_log
from rdflib import Graph

SAMPLES = 200_000


def read_ranges(spec_paths: list[str]) -> tuple[dict, dict]:
    """Object name -> (x0, x1, y0, y1) and light name -> (i0, i1, t0, t1), from the spec files."""
    spec = Graph()
    for path in spec_paths:
        spec.parse(path)

    def values(node, *fields):
        found = [spec.value(node, f) for f in fields]
        if any(
            v is None
            or not isinstance(v.toPython(), (int, float))
            and not hasattr(v.toPython(), "as_tuple")
            for v in found
        ):
            raise SystemExit(f"{node}: a range is missing or not a number")
        return tuple(float(v) for v in found)

    objects, lights = {}, {}
    for req in spec.subjects(None, CP.ObjectPositionRequirement):
        name = str(spec.value(spec.value(req, CP.hasTaskObject), CP.name))
        objects[name] = values(
            spec.value(req, CP.hasAreaConfiguration),
            CP.areaXMin,
            CP.areaXMax,
            CP.areaYMin,
            CP.areaYMax,
        )
    for req in spec.subjects(None, CP.LightingRequirement):
        lights[str(spec.value(req, CP.lightName))] = values(
            req,
            CP.intensityMin,
            CP.intensityMax,
            CP.colorTemperatureMin,
            CP.colorTemperatureMax,
        )
    if not objects:
        raise SystemExit("The spec files declare no cp:ObjectPositionRequirement")
    return dict(sorted(objects.items())), dict(sorted(lights.items()))


def sample_starts(
    objects: dict, lights: dict, min_distance: float, n: int, rng
) -> dict[str, np.ndarray]:
    """Uniform starts over the ranges, redrawn while two objects are closer than ``min_distance``."""
    kept, total = [], 0
    while total < n:
        xy = {
            k: np.column_stack([rng.uniform(r[0], r[1], n), rng.uniform(r[2], r[3], n)])
            for k, r in objects.items()
        }
        ok = np.ones(n, bool)
        for a, b in combinations(objects, 2):
            ok &= np.linalg.norm(xy[a] - xy[b], axis=1) >= min_distance
        if not ok.any():
            raise SystemExit(
                "--min-distance leaves no valid start in the spec's ranges"
            )
        kept.append({k: v[ok] for k, v in xy.items()})
        total += int(ok.sum())
    starts = {k: np.concatenate([d[k] for d in kept])[:n] for k in objects}
    for k, r in lights.items():
        starts[k] = np.column_stack(
            [rng.uniform(r[0], r[1], n), rng.uniform(r[2], r[3], n)]
        )
    return starts


def factors(
    starts: dict[str, np.ndarray], objects: dict, lights: dict
) -> dict[str, np.ndarray]:
    result = {}
    for name in objects:
        result[f"{name}.x"], result[f"{name}.y"] = (
            starts[name][:, 0],
            starts[name][:, 1],
        )
    for a, b in combinations(objects, 2):
        result[f"distance({a},{b})"] = np.linalg.norm(
            starts[a][:, :2] - starts[b][:, :2], axis=1
        )
    for name in lights:
        result[f"{name}.intensity"], result[f"{name}.temperature"] = (
            starts[name][:, 0],
            starts[name][:, 1],
        )
    return result


def fisher_greater(a: int, b: int, c: int, d: int) -> float:
    """P(at least ``a`` failures inside), given a/b failed/succeeded inside and c/d outside."""
    inside, failed, total = a + b, a + c, a + b + c + d
    return sum(
        math.comb(failed, k) * math.comb(total - failed, inside - k)
        for k in range(a, min(inside, failed) + 1)
    ) / math.comb(total, inside)


def benjamini_hochberg(p: list[float]) -> list[float]:
    q, lowest = [0.0] * len(p), 1.0
    for rank, i in reversed(
        list(enumerate(sorted(range(len(p)), key=p.__getitem__), 1))
    ):
        lowest = min(lowest, p[i] * len(p) / rank)
        q[i] = lowest
    return q


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--dataset", required=True, help="local LeRobot dataset folder")
    parser.add_argument(
        "--spec",
        required=True,
        nargs="+",
        help="object pose spec, and optionally the lighting spec",
    )
    parser.add_argument(
        "--rollout",
        nargs="*",
        default=[],
        help="rollout logs of one policy trained on this dataset",
    )
    parser.add_argument(
        "--bins",
        type=int,
        default=3,
        help="bins per factor, each equally likely at evaluation (default 3)",
    )
    parser.add_argument(
        "--min-distance",
        type=float,
        default=0.11,
        help="closest start the evaluation allows, in m (default 0.11)",
    )
    parser.add_argument(
        "--min-density",
        type=float,
        default=0.75,
        help="below this a cell is under-represented (default 0.75)",
    )
    parser.add_argument(
        "--top", type=int, default=10, help="cells to print (default 10)"
    )
    parser.add_argument(
        "--propose",
        type=int,
        default=0,
        metavar="N",
        help="also propose N starts to record, inside the top cell",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", help="write the full result as JSON")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    objects, lights = read_ranges(args.spec)
    expected = sample_starts(objects, lights, args.min_distance, SAMPLES, rng)
    expected_f = factors(expected, objects, lights)

    placements = read_initial_placements(args.dataset)
    index = {e: i for i, e in enumerate(placements.episode_indices)}
    demos = {k: np.full((len(index), 2), np.nan) for k in [*objects, *lights]}
    for p in placements.placements:
        if p.object_name in objects:
            demos[p.object_name][index[p.episode_index]] = p.x, p.y
    for name, episodes in read_first_frame_vectors(
        args.dataset, LIGHTING_KEY_PREFIX, len(LIGHTING_NAMES)
    ).items():
        if name in lights:
            for e, v in episodes.items():
                demos[name][index[e]] = v
    missing = [k for k, v in demos.items() if not np.isfinite(v).all()]
    if missing:
        raise SystemExit(
            f"The dataset has missing start values for: {', '.join(missing)}"
        )
    demo_f = factors(demos, objects, lights)

    runs = [r for path in args.rollout for r in read_rollout_log(path).finished_runs]
    failed = np.array([not r.succeeded for r in runs], bool)
    run_f = {}
    if runs:
        run_f = factors(
            {
                **{
                    k: np.array([r.object_positions[k][:2] for r in runs])
                    for k in objects
                },
                **{k: np.array([r.lighting[k] for r in runs]) for k in lights},
            },
            objects,
            lights,
        )

    # Inner edges at quantiles of the evaluation's starts; the outer bins are open, so nothing is dropped.
    edges = {
        k: np.quantile(v, np.arange(1, args.bins) / args.bins)
        for k, v in expected_f.items()
    }
    place = lambda values: {k: np.digitize(v, edges[k]) for k, v in values.items()}
    expected_b, demo_b, run_b = place(expected_f), place(demo_f), place(run_f)

    base = failed.mean() if runs else None
    cells = []
    for a, b in combinations(expected_f, 2):
        for i in range(args.bins):
            for j in range(args.bins):
                inside = lambda d: (d[a] == i) & (d[b] == j)  # noqa: B023
                share = float(inside(expected_b).mean())
                if share < 0.02:
                    continue  # nearly impossible at evaluation
                n = int(inside(demo_b).sum())
                bounds = {
                    k: [
                        None if m == 0 else round(float(edges[k][m - 1]), 4),
                        None if m == args.bins - 1 else round(float(edges[k][m]), 4),
                    ]
                    for k, m in ((a, i), (b, j))
                }
                cell = {
                    "cell": bounds,
                    "expected_share": round(share, 4),
                    "demos": n,
                    "density": round(n / len(index) / share, 3),
                }
                if runs:
                    hit = inside(run_b)
                    k, f = int(hit.sum()), int((failed & hit).sum())
                    # Shrink towards the overall failure rate with a weight of 5 runs.
                    cell.update(
                        runs=k,
                        failures=f,
                        priority=round(share * (f + 5 * base) / (k + 5), 4),
                        p=fisher_greater(
                            f,
                            k - f,
                            int(failed.sum()) - f,
                            len(runs) - k - int(failed.sum()) + f,
                        ),
                    )
                cells.append(cell)
    if runs:
        for cell, q in zip(cells, benjamini_hochberg([c["p"] for c in cells])):
            cell["q"] = round(q, 4)
            cell["p"] = round(cell["p"], 5)
        cells.sort(key=lambda c: (c["p"], -c["priority"]))
    else:
        cells.sort(key=lambda c: c["density"])
    for cell in cells:
        cell["under_represented"] = cell["density"] < args.min_density

    print(
        f"{len(index)} demonstrations, {len(runs)} runs ({int(failed.sum())} failed), {len(cells)} joint cells checked"
    )
    print(
        f"{sum(c['under_represented'] for c in cells)} cells are under-represented (density < {args.min_density:g})\n"
    )
    for c in cells[: args.top]:
        text = " AND ".join(f"{k} {_span(v)}" for k, v in c["cell"].items())
        line = f"{text}\n    demos {c['demos']}, density {c['density']:.2f}{' (under-represented)' if c['under_represented'] else ''}"
        if runs:
            line += f"; failed {c['failures']}/{c['runs']}, p={c['p']:.3g}, q={c['q']:.3g}, priority {c['priority']:.3f}"
        print(line)

    result = {
        "demonstrations": len(index),
        "runs": len(runs),
        "failures": int(failed.sum()),
        "cells": cells,
    }
    if args.propose:
        target = cells[0]["cell"]
        inside = np.ones(SAMPLES, bool)
        for k, (lo, hi) in target.items():
            inside &= (expected_f[k] >= (-np.inf if lo is None else lo)) & (
                expected_f[k] < (np.inf if hi is None else hi)
            )
        chosen = np.flatnonzero(inside)[: args.propose]
        result["proposal"] = {
            "target": target,
            "starts": [
                {k: [round(float(x), 4) for x in v[i]] for k, v in expected.items()}
                for i in chosen
            ],
        }
        print(f"\nProposed {len(chosen)} new starts in the first cell above")
    if args.output:
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, indent=2) + "\n")
        print(f"Wrote {path}")


def _span(bounds: list) -> str:
    lo, hi = bounds
    return (
        f"< {hi:g}" if lo is None else f">= {lo:g}" if hi is None else f"{lo:g}..{hi:g}"
    )


if __name__ == "__main__":
    main()
