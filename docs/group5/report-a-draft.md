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

The December 22 V3 snapshot contains 211 episodes and 126,145 frames at 60 fps. The coverage figures above apply to the earlier 206-episode snapshot. Coverage of the new snapshot and V3 policy performance are pending confirmation. [December 22 V3 metadata](https://huggingface.co/datasets/luikdb/cup-stacking-v3/blob/84aa1d8a5cf90b4741466b4a37d701fc205165d3/meta/info.json)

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
| V3 demonstrations, December 22 | [211-episode V3 snapshot](https://huggingface.co/datasets/luikdb/cup-stacking-v3/tree/84aa1d8a5cf90b4741466b4a37d701fc205165d3) | Public. Coverage verification and training revision pending confirmation. |
| Policy checkpoint | [V2 ACT checkpoint, pinned revision](https://huggingface.co/hank8294/act-cup-stacking-v2/tree/38bc34309a9bb8d96664217a6bf84011ea8e8cc1) | Public. Verified unauthenticated access to `model.safetensors`. Confirm the final checkpoint before submission. |
