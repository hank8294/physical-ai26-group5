# Group 5 Cup Stacking | Role A report draft

## 1. Task description

The task is to pick up a blue cup and stack it on a pink cup using a simulated Franka arm. The arm must locate the cups, grasp the blue cup, lift it, and position it above the pink cup. The evaluator checks the final cup positions. The blue cup must be within 2 cm of the pink cup along each horizontal axis and 8–10 cm higher.

We use the course environment `HCIS-CupStacking-SingleArm-v0` for demonstration collection and `eval/cup_stacking_eval.py` for policy evaluation. Each evaluation episode starts with randomized cup positions and lighting, and the task instruction can refer to the cups by name or color. The evaluator allows 20 seconds per episode. The front and wrist camera observations provide views of the workspace and the gripper.

Our objective is to train an Action Chunking Transformer (ACT) policy by imitation learning and evaluate how well it stacks cups across those conditions. We check demonstration coverage against the evaluation environment and use rollout outcomes to decide where additional demonstrations would be useful.

Sources for §1. [Data collection and success criteria](https://github.com/hank8294/physical-ai26-group5/blob/main/docs/data_collection.md) · [Cup stacking evaluation configuration](https://github.com/hank8294/physical-ai26-group5/blob/main/eval/cup_stacking_eval.py) · [Rollout protocol](https://github.com/hank8294/physical-ai26-group5/blob/main/docs/rollout.md)

## 5. Discussion | evidence available on December 18

The initial dataset contained 70 episodes and did not meet the three coverage specifications. The expanded dataset contained 171 episodes and improved blue-cup position coverage from 4/16 to 13/16 grid cells, pink-cup position coverage from 3/16 to 16/16, and lighting coverage from 2/9 to 9/9. The group used v2 as the policy training baseline.

The v2 ACT baseline achieved 25 successful episodes in 50 rollouts using seed 42, as reported in PR #3. The v1 dataset was not used to train a baseline, so the increase in data coverage cannot be reported as a measured v1-to-v2 change in policy success rate. Complete this section after C compares the v2 rollout with its coverage store and identifies the conditions associated with failures. If there is a further iteration, report the comparison under the same evaluation settings and distinguish it from the v1-to-v2 coverage comparison.

[Coverage specifications and verification log](https://github.com/hank8294/physical-ai26-group5/blob/main/my_specs/README.md) · [V2 ACT baseline results](https://github.com/hank8294/physical-ai26-group5/pull/3)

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
| Policy checkpoint | [V2 ACT checkpoint](https://huggingface.co/hank8294/act-cup-stacking-v2) | PR #3 reports the model is private. Confirm the final checkpoint and evaluator access before submission. |
