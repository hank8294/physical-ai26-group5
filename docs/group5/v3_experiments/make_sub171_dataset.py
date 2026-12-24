"""Write the 171-episode subset of cup-stacking-v3 as a verification-only dataset.

Copies meta/info.json, meta/tasks.parquet and the data rows of the chosen episodes (no videos), which is all
scripts/store.py reads. Episodes: 108 of v2's 171 drawn with numpy seed 42, plus the 63 new ones (171-233).

    python make_sub171_dataset.py <cup-stacking-v3 folder> <output folder>
"""

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

src, out = Path(sys.argv[1]), Path(sys.argv[2])
if out.exists():
    sys.exit(f"{out} already exists")
episodes = np.sort(
    np.r_[
        np.random.default_rng(42).choice(171, 108, replace=False), np.arange(171, 234)
    ]
)
info = json.loads((src / "meta/info.json").read_text())
if info["total_episodes"] != 234:
    sys.exit(
        f"expected cup-stacking-v3 with 234 episodes, found {info['total_episodes']}"
    )
table = pa.concat_tables(
    [pq.read_table(f) for f in sorted((src / "data").glob("**/*.parquet"))]
)
table = table.filter(
    pc.is_in(
        table["episode_index"],
        value_set=pa.array(episodes, table["episode_index"].type),
    )
)
if table.num_rows != 103725:
    sys.exit(f"expected 103725 frames, found {table.num_rows}")
(out / "meta").mkdir(parents=True)
(out / "data/chunk-000").mkdir(parents=True)
pq.write_table(table, out / "data/chunk-000/file-000.parquet")
shutil.copy(src / "meta/tasks.parquet", out / "meta/tasks.parquet")
info.update(total_episodes=171, total_frames=table.num_rows, splits={"train": "0:171"})
(out / "meta/info.json").write_text(json.dumps(info, indent=4) + "\n")
print(f"{out}: {len(episodes)} episodes, {table.num_rows} frames")
print("episodes:", ",".join(map(str, episodes)))
