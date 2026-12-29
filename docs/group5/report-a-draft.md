# Group 5 Cup Stacking | Role A report draft

## 1. Task description

The task is to pick up a blue cup and stack it on a pink cup using a simulated Franka arm. The arm must locate the cups, grasp the blue cup, lift it, and position it above the pink cup. The evaluator checks the final cup positions. The blue cup must be within 2 cm of the pink cup along each horizontal axis and 8–10 cm higher.

We use the course environment `HCIS-CupStacking-SingleArm-v0` for demonstration collection and `eval/cup_stacking_eval.py` for policy evaluation. Each evaluation episode starts with randomized cup positions and lighting, and the task instruction can refer to the cups by name or color. The evaluator allows 20 seconds per episode. The front and wrist camera observations provide views of the workspace and the gripper.

Our objective is to train an Action Chunking Transformer (ACT) policy by imitation learning and evaluate how well it stacks cups across those conditions. We check demonstration coverage against the evaluation environment and use rollout outcomes to decide where additional demonstrations would be useful.

Sources for §1. [Data collection and success criteria](https://github.com/hank8294/physical-ai26-group5/blob/main/docs/data_collection.md) · [Cup stacking evaluation configuration](https://github.com/hank8294/physical-ai26-group5/blob/main/eval/cup_stacking_eval.py) · [Rollout protocol](https://github.com/hank8294/physical-ai26-group5/blob/main/docs/rollout.md)

## 5. Discussion

The initial dataset contained 70 episodes and did not meet the three coverage specifications. The expanded dataset contained 171 episodes and improved blue-cup position coverage from 4/16 to 13/16 grid cells, pink-cup position coverage from 3/16 to 16/16, and lighting coverage from 2/9 to 9/9. The group used v2 as the policy training baseline.

The v2 ACT baseline achieved 25 successful episodes in 50 rollouts using seed 42. C's comparison with the v2 coverage store found 24/40 successes (60%) within coverage and 1/10 (10%) outside coverage. In all 10 runs outside coverage, the blue cup started in the upper-left gap at x = 8.80–8.95 m and y = 6.53–6.58 m. Nine of these runs failed. Failures also appeared in adjacent cells with about three demonstrations per cell. This comparison identifies a priority for additional data collection, though the outside-coverage sample contains only ten runs.

For the next iteration, C recommends targeting blue-cup starts at x = 8.80–8.95 m and y = 6.48–6.58 m, with some additional demonstrations under dark, warm lighting. The lighting result is exploratory because the number of evaluation runs in each lighting cell was small. A further policy should be compared against the v2 baseline under the same evaluation settings. The v1 dataset was used to compare coverage and had no trained policy, so it provides no earlier policy success rate.

[Coverage specifications and V2 rollout comparison](https://github.com/hank8294/physical-ai26-group5/blob/b733fd4981422a8a41b8419780e777cbcb012242/my_specs/README.md) · [V2 ACT baseline results](https://github.com/hank8294/physical-ai26-group5/pull/3)

For the December 21 V3 snapshot (206 episodes), blue-cup position coverage rose from 13/16 grid cells in V2 to 15/16. Pink-cup position and lighting coverage remained at 16/16 and 9/9, respectively. The verification record lists aggregate coverage and does not identify which blue-cup cell remained uncovered. [V3 coverage verification](https://github.com/hank8294/physical-ai26-group5/blob/7ad3b221f2b6b2a9637efd5a2a3f4c0603d37c69/my_specs/README.md)

The 234-episode V3 training snapshot contains 141,210 frames. Blue-cup and pink-cup position coverage reached 16/16 grid cells each, and lighting coverage reached 9/9. [V3 coverage verification](https://github.com/hank8294/physical-ai26-group5/blob/c45fdd1636f13bf3f51228150d137206e4f6e4fc/my_specs/README.md) · [234-episode V3 metadata](https://huggingface.co/datasets/luikdb/cup-stacking-v3/blob/463c453835e2f44edb6b7f3459e17838e06ed13b/meta/info.json)

In the matched December 24 evaluation, both policies ran 50 episodes per seed using seeds 42 and 43. ACT V2 succeeded in 47/100 episodes and ACT V3 in 68/100, an improvement of 21 percentage points. In the three blue-cup cells missing from V2 coverage, success rose from 2/24 to 15/24. The earlier 25/50 result was from the initial V2 evaluation. [V3 experiment results](https://github.com/hank8294/physical-ai26-group5/blob/main/docs/group5/v3_experiments/README.md)

Against the V2 coverage store, ACT V2 succeeded in 45/76 covered episodes (59%) and 2/24 uncovered episodes (8%). All 24 uncovered episodes placed the blue cup in the three missing top-row cells. The team reports that every episode across all 11 V3 rollout logs was within the V3 coverage store. This means the 32 failures in the 100-episode ACT V3 evaluation occurred despite meeting the per-object coverage criteria. [Coverage comparison](https://github.com/hank8294/physical-ai26-group5/blob/c45fdd1636f13bf3f51228150d137206e4f6e4fc/my_specs/README.md#beforeafter-comparison-v2-vs-v3--改善前後比較)

The remaining ACT V3 failures show a limitation of checking each cup's position independently. At starting separations of at least 30 cm, the training dataset contained five demonstrations and ACT V3 succeeded in 4/18 evaluation episodes. The 171-episode V3 subset achieved 75/100 using the same number of demonstrations and training steps as V2. The subset was selected to retain new scenarios, so the result supports targeted data collection and does not establish how performance scales with dataset size. Diffusion V3 achieved 83/100 under the matched evaluation and 10/18 at starting separations of at least 30 cm. D identifies Diffusion V3 as the submission policy on slide 12 of the group presentation. [Per-episode results](https://github.com/hank8294/physical-ai26-group5/blob/main/docs/group5/v3_experiments/rollout_results.csv) · [Group presentation](https://docs.google.com/presentation/d/1Uh_U4Iwcyt8VwAT7FSOEFZc_uZLjxHmszEpZqPM4458/edit)

## 6. Work distribution | awaiting team confirmation

| Role | Report ownership | Evidence to collect for the final table |
| --- | --- | --- |
| A | Sections 1, 5, 6, 7 and final integration | Author name and contribution percentage |
| B | Section 2 | Author name, contribution percentage, collection method and delivered media |
| C | Section 4, data quality | Author name, contribution percentage and final coverage analysis |
| D | Sections 3 and 4, policy results | Author name, contribution percentage and evaluated checkpoint |

Confirm authors and actual contribution percentages with the team before finalizing the report. Percentages must add up to 100%.

## 7. Resources | verified links and outstanding access

| Resource | Link | Status |
| --- | --- | --- |
| Source code | [Group 5 GitHub repository](https://github.com/hank8294/physical-ai26-group5) | Public |
| V1 demonstrations | [Cup stacking demonstrations, pinned revision](https://huggingface.co/datasets/luikdb/cup-stacking-demos/tree/1e4808fc25e0b6b09c58c139ab3db0b58918cf05) | Public, 70 episodes |
| V2 demonstrations | [Cup stacking V2, pinned revision](https://huggingface.co/datasets/luikdb/cup-stacking-v2/tree/7f0c9bab2bd6450d6734a881be32f1a80e7e08fc) | Public, 171 episodes |
| V3 demonstrations, December 21 | [206-episode V3 snapshot](https://huggingface.co/datasets/luikdb/cup-stacking-v3/tree/029e5dfdd7e017668042cac3684ea3069bb118c3) | Public. This revision was used for the reported V3 coverage verification. |
| V3 demonstrations, December 22 | [234-episode V3 snapshot](https://huggingface.co/datasets/luikdb/cup-stacking-v3/tree/463c453835e2f44edb6b7f3459e17838e06ed13b) | Public. Used to train and verify the full-dataset V3 policy. |
| Baseline checkpoint | [V2 ACT checkpoint, pinned revision](https://huggingface.co/hank8294/act-cup-stacking-v2/tree/38bc34309a9bb8d96664217a6bf84011ea8e8cc1) | Public. Verified unauthenticated access to `model.safetensors`. |
| V3 policy checkpoints | [ACT V3](https://huggingface.co/hank8294/act-cup-stacking-v3/tree/780bbd66e203b672be125447bd6d89e09def251c) · [ACT V3 subset](https://huggingface.co/hank8294/act-cup-stacking-v3-sub171/tree/87fb1df366050a87e5b71039599b964337275b7c) · [Diffusion V3](https://huggingface.co/hank8294/diffusion-cup-stacking-v3/tree/2aec6e9c8c6981b98246803956415fbe717476f7) | Public. Verified unauthenticated access to each `model.safetensors` file. D's presentation identifies Diffusion V3 as the submission policy. |
| V3 evaluation evidence | [Raw rollout logs](https://github.com/hank8294/physical-ai26-group5/tree/main/docs/group5/v3_experiments/rollout_logs) · [Figures](https://github.com/hank8294/physical-ai26-group5/tree/main/docs/group5/v3_experiments/figures) | Public. Includes the matched V2 and V3 evaluations. |
