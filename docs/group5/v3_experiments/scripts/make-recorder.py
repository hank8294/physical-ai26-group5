# Writes outputs/video/rollout_record.py: a copy of scripts/rollout.py that plays only the episodes in
# $REC_EPISODES and saves camera video and cup/hand positions to $REC_DIR. The repo file is not changed.
import os
s = open("scripts/rollout.py").read()
def sub(a, b):
    global s
    assert s.count(a) == 1, (s.count(a), a)
    s = s.replace(a, b)
sub('path = os.path.join("outputs", "rollout", f"{time.strftime(\'%Y%m%d-%H%M%S\')}.jsonl")',
    'path = os.path.join(os.environ["REC_DIR"], "episodes.jsonl")')
sub('obs_dict, _ = reset_rollout_round(env, 0)', 'obs_dict, _ = reset_rollout_round(env, REC_IDS[0])')
sub('obs_dict, _ = reset_rollout_round(env, episodes_done)', 'obs_dict, _ = reset_rollout_round(env, REC_IDS[episodes_done])')
sub('rollout_log.write_episode(episodes_done + e,', 'rollout_log.write_episode(REC_IDS[episodes_done + e],')
sub('def main():\n', '''REC_IDS = [int(x) for x in os.environ["REC_EPISODES"].split(",")]


class Recorder:
    def __init__(self, env):
        self.robot = env.scene["robot"]
        self.cups = [env.scene["blue_cup"], env.scene["pink_cup"]]
        self.hand = self.robot.body_names.index("panda_hand")
        self.origin = env.scene.env_origins[0]
        self.frames, self.rows = [], []

    def step(self, obs):
        if len(self.rows) % 2 == 0:
            self.frames.append(np.concatenate([obs[k][0].cpu().numpy().astype(np.uint8)[..., :3] for k in ("front", "wrist")], axis=1))
        pos = [c.data.root_pos_w[0] - self.origin for c in self.cups] + [self.robot.data.body_pos_w[0, self.hand] - self.origin]
        self.rows.append(torch.cat(pos + [self.robot.data.joint_pos[0, 7:9]]).cpu().numpy())

    def save(self, name):
        import imageio
        base = os.path.join(os.environ["REC_DIR"], name)
        with imageio.get_writer(base + ".mp4", fps=30, codec="libx264", quality=7, macro_block_size=16) as w:
            for f in self.frames:
                w.append_data(f)
        np.savez_compressed(base + ".npz", rows=np.array(self.rows), columns="blue xyz, pink xyz, hand xyz, finger1, finger2; 60 Hz")


def main():
''')
sub('        policy.reset()\n        controller.reset()\n', '        policy.reset()\n        controller.reset()\n        recorder = Recorder(env)\n')
sub('                actions = policy.get_action(policy_obs_dict)', '                recorder.step(policy_obs_dict)\n                actions = policy.get_action(policy_obs_dict)')
sub('        rollout_log.flush()\n', '        rollout_log.flush()\n        recorder.save(f"ep{REC_IDS[episodes_done]:02d}-{status}")\n')
os.makedirs("outputs/video", exist_ok=True)
open("outputs/video/rollout_record.py", "w").write(s)
compile(s, "rollout_record.py", "exec")
print("ok")
