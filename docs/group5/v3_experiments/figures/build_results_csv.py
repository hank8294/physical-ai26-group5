"""Merge ../rollout_logs/*.jsonl into ../rollout_results.csv: one row per seed and episode, 1 = success."""

import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
MODELS = {
    "act_v2": "act-v2-100k", "act_v3_20k": "act-v3-20k", "act_v3_60k": "act-v3-60k", "act_v3_100k": "act-v3-100k",
    "act_v3_140k": "act-v3-140k", "act_v3_140k_exec50": "act-v3-140k-exec50", "act_v3_140k_exec25": "act-v3-140k-exec25",
    "act_v3_sub171": "act-v3-sub171-100k", "diffusion_v3_65k": "diffusion-v3-65k",
}  # fmt: skip
rows = {}
for column, name in MODELS.items():
    for seed in (42, 43):
        path = HERE / "rollout_logs" / f"{name}_seed{seed}.jsonl"
        if not path.exists():
            continue
        header, *episodes = [json.loads(line) for line in path.read_text().splitlines()]
        assert header["seed"] == seed and len(episodes) == 50, path
        for e in episodes:
            f = e["factors"]
            start = [
                *f["object_position"]["blue_cup"][:2],
                *f["object_position"]["pink_cup"][:2],
                *f["lighting"]["rect_light"],
            ]
            row = rows.setdefault((seed, e["episode"]), {"start": start})
            assert row["start"] == start, (
                f"{path}: episode {e['episode']} starts differently"
            )
            row[column] = int(e["status"] == "succeeded")
names = ["blue_x", "blue_y", "pink_x", "pink_y", "light_intensity", "light_temperature"]
with (HERE / "rollout_results.csv").open("w", newline="") as out:
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(["seed", "episode", *names, *MODELS])
    for (seed, episode), row in sorted(rows.items()):
        writer.writerow(
            [
                seed,
                episode,
                *(round(v, 5) for v in row["start"]),
                *(row.get(c, "") for c in MODELS),
            ]
        )
