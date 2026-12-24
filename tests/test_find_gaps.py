"""scripts/find_gaps.py: joint coverage gaps that per-object grids miss."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from find_gaps import benjamini_hochberg, fisher_greater

CP = "http://taica.course/cp/ontology#"


def _write_inputs(root: Path, n: int = 600) -> None:
    """Demos and runs over blue x 0..0.2, pink x 0.2..0.4; demos skip and runs fail when blue is left and pink is right."""
    rng = np.random.default_rng(0)
    blue = np.column_stack([rng.uniform(0, 0.2, n), rng.uniform(0, 0.2, n), np.ones(n)])
    pink = np.column_stack(
        [rng.uniform(0.2, 0.4, n), rng.uniform(0, 0.2, n), np.ones(n)]
    )
    gap = (blue[:, 0] < 0.066) & (pink[:, 0] > 0.334)
    b, p = blue[~gap], pink[~gap]
    (root / "data").mkdir()
    (root / "meta").mkdir()
    vector = pa.list_(pa.float64())
    pq.write_table(
        pa.table(
            {
                "episode_index": np.arange(len(b)),
                "frame_index": np.zeros(len(b), int),
                "object_position.blue": pa.array(b.tolist(), vector),
                "object_position.pink": pa.array(p.tolist(), vector),
            }
        ),
        root / "data" / "0.parquet",
    )
    features = {f"object_position.{k}": {"shape": [3]} for k in ("blue", "pink")}
    (root / "meta" / "info.json").write_text(json.dumps({"features": features}))
    runs = [{"type": "header", "version": 1}] + [
        {
            "type": "episode",
            "episode": i,
            "status": "failed" if gap[i] else "succeeded",
            "factors": {
                "object_position": {"blue": blue[i].tolist(), "pink": pink[i].tolist()}
            },
        }
        for i in range(200)
    ]
    (root / "run.jsonl").write_text("\n".join(map(json.dumps, runs)))
    spec = f"@prefix cp: <{CP}> .\n@prefix s: <http://x#> .\n"
    for name, x0, x1 in (("blue", 0.0, 0.2), ("pink", 0.2, 0.4)):
        spec += (
            f's:{name} a cp:ObjectPositionRequirement ; cp:hasTaskObject [ cp:name "{name}" ] ; '
            f"cp:hasAreaConfiguration [ cp:areaXMin {x0} ; cp:areaXMax {x1} ; cp:areaYMin 0.0 ; cp:areaYMax 0.2 ] .\n"
        )
    (root / "spec.ttl").write_text(spec)


@pytest.mark.parametrize("with_rollout", [True, False])
def test_finds_the_joint_gap(tmp_path, with_rollout):
    _write_inputs(tmp_path)
    command = [
        sys.executable,
        str(ROOT / "scripts" / "find_gaps.py"),
        "--dataset",
        str(tmp_path),
        "--spec",
        str(tmp_path / "spec.ttl"),
        "--propose",
        "20",
        "--output",
        str(tmp_path / "gaps.json"),
    ]
    if with_rollout:
        command += ["--rollout", str(tmp_path / "run.jsonl")]
    subprocess.run(command, check=True)
    result = json.loads((tmp_path / "gaps.json").read_text())
    joint = next(
        c
        for c in result["cells"]
        if set(c["cell"]) == {"blue.x", "pink.x"}
        and c["cell"]["blue.x"][0] is None
        and c["cell"]["pink.x"][1] is None
    )
    assert joint["under_represented"] and joint["density"] < 0.1
    if with_rollout:
        assert result["cells"][0]["q"] < 0.01
    assert len(result["proposal"]["starts"]) == 20
    for start in result["proposal"]["starts"]:
        assert np.hypot(*(np.array(start["blue"]) - start["pink"])) >= 0.109


def test_statistics():
    assert fisher_greater(3, 0, 0, 3) == pytest.approx(1 / 20)
    assert fisher_greater(0, 3, 3, 0) == pytest.approx(1)
    assert benjamini_hochberg([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.04, 0.04])
