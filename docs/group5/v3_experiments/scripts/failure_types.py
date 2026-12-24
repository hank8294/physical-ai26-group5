"""Classify how recorded rollout rounds failed, from the cup positions saved by make-recorder.py / record-videos.sh.

Usage: python failure_types.py <video_dir> <rollout_logs_dir> <out.csv>
<video_dir> holds diffusion-v3/ and act-v3-140k/ with ep<NN>-<status>.npz (60 Hz).

A cup that never rises 3 cm above its resting height was not grasped; otherwise it was placed off target.
Rounds were picked mostly because they failed in the scored run, so the counts are not success rates.
"""
import ast, csv, glob, json, math, os, struct, sys, zipfile

SETTLED = 90  # steps; the cups are dropped onto the table at the start of a round


def load(path):  # reads the npz without numpy; columns: blue xyz, pink xyz, hand xyz, finger1, finger2
    data = zipfile.ZipFile(path).read("rows.npy")
    n = struct.unpack("<H", data[8:10])[0]
    head = ast.literal_eval(data[10:10 + n].decode())
    rows, cols = head["shape"]
    v = struct.unpack(f"<{rows * cols}{ {'<f4': 'f', '<f8': 'd'}[head['descr']] }".replace(" ", ""), data[10 + n:])
    return [v[i * cols:(i + 1) * cols] for i in range(rows)]


videos, logs, out = sys.argv[1:]
with open(out, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["model", "episode", "scored_run", "replay", "type", "start_cup_distance_m", "closest_cup_distance_m"])
    for model, log in (("diffusion-v3", "diffusion-v3-65k_seed42"), ("act-v3-140k", "act-v3-140k_seed42")):
        with open(os.path.join(logs, log + ".jsonl")) as g:
            scored = {x["episode"]: x["status"] for x in map(json.loads, g) if x["type"] == "episode"}
        for p in sorted(glob.glob(os.path.join(videos, model, "*.npz"))):
            ep, status = os.path.basename(p)[2:-4].split("-")
            rows = load(p)[SETTLED:]
            lifted = max(q[2] for q in rows) - rows[0][2] >= 0.03
            kind = "" if status == "succeeded" else "placed off target" if lifted else "grasp failed (cup never lifted)"
            dist = [math.dist(q[:2], q[3:5]) for q in rows]
            w.writerow([model, int(ep), scored[int(ep)], status, kind, f"{dist[0]:.3f}", f"{min(dist):.3f}"])
