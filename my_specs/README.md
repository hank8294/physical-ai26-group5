# Cup Stacking Data Verification Specs (Role C)

English version first, Chinese version below.

## Files

| File | STAR-Gen axis | What it checks |
| --- | --- | --- |
| `object_pose.ttl` | Object Poses (VB-POSE) | Initial positions of the blue cup and pink cup |
| `image_augmentation.ttl` | Image Augmentations (V-AUG) | Intensity and color temperature of `rect_light` |
| `object_property.ttl` | Object Properties (S-PROP) | Whether the task text refers to objects by name or by color |

The same specs are used for dataset v1 and v2, so the two versions can be compared directly.

## Why these values

### Object pose

| Object | x range (m) | y range (m) | Grid | Min episodes per cell |
| --- | --- | --- | --- | --- |
| blue_cup | 8.80 to 9.00 | 6.38 to 6.58 | 4 x 4 | 3 |
| pink_cup | 9.00 to 9.20 | 6.38 to 6.58 | 4 x 4 | 3 |

- Range: taken from `eval/cup_stacking_eval.py`. The blue cup is centered at (8.90, 6.48) and the pink cup at (9.10, 6.48), both randomized by ±0.10 m. We want to know whether the training data covers the positions the policy will see at evaluation time, so the range follows the eval file and not the default training config.
- 4 x 4 grid: each cell is 5 cm. When the cup moves by about 5 cm, the approach and grasp trajectory of the arm changes noticeably.
- 3 episodes per cell: one episode in a cell could be a coincidence. Three means the region has repeated demonstrations. 16 cells x 3 = 48 episodes at minimum, and since positions are random, about 100+ episodes are needed in practice.

### Lighting

| Item | Range | Bins |
| --- | --- | --- |
| Intensity | 2500 to 8000 | 3 |
| Color temperature | 3000 to 6500 K | 3 |
| Min episodes per cell | 3 | 9 cells in total |

- Range: taken from the eval file.
- 3 x 3 bins: dark, medium, bright crossed with warm, neutral, cool, so extreme combinations are also checked.

### Color reference

- At least 10 episodes for each phrase: "blue cup", "blue object", "pink cup", "pink object".
- The phrases come from the eval file and are not changed. The eval file uses name and color references 50/50, while the default training config uses color references only 1% of the time.
- Note: ACT and Diffusion Policy do not use the task text, so this check mainly records the gap between the data and the eval conditions.

## Default training config vs eval file

| Item | Training default (`cup_stacking_env_cfg.py`) | Eval (`eval/cup_stacking_eval.py`) |
| --- | --- | --- |
| Blue cup | center (8.95, 6.52), ±0.05 m | center (8.90, 6.48), ±0.10 m |
| Pink cup | center (9.07, 6.43), +0.02 to +0.05 m | center (9.10, 6.48), ±0.10 m |
| Light intensity | 4500 to 5500 | 2500 to 8000 |
| Color temperature | 5300 to 5900 K | 3000 to 6500 K |
| Color reference ratio | 1% | 50% |

## How to run

    uv run python scripts/store.py ingest --dataset datasets/<HF_USER>/<repo_name> --name <store_name> --task HCIS-CupStacking-SingleArm-v0

    uv run python scripts/store.py verify --store stores/<store_name> --spec my_specs/object_pose.ttl my_specs/image_augmentation.ttl my_specs/object_property.ttl

## Verification log

| Version | Dataset | Episodes | Blue cup | Pink cup | Lighting | Color reference |
| --- | --- | --- | --- | --- | --- | --- |
| v1 (12/16) | `luikdb/cup-stacking-demos` @ `1e4808fc25e0b6b09c58c139ab3db0b58918cf05` | 70 | 4/16 cells | 3/16 cells | 2/9 cells | 1/70 episodes |
| v2 (12/17) | `luikdb/cup-stacking-v2` @ `7f0c9bab2bd6450d6734a881be32f1a80e7e08fc` | 171 | 13/16 cells | 16/16 cells | 9/9 cells | 85/171 episodes |
| v3 (12/21) | `luikdb/cup-stacking-v3` @ `029e5dfdd7e017668042cac3684ea3069bb118c3` | 206 | 15/16 cells | 16/16 cells | 9/9 cells | 106/206 episodes |
| v3 (12/22) | `luikdb/cup-stacking-v3` @ `463c453835e2f44edb6b7f3459e17838e06ed13b` | 234 | 16/16 cells | 16/16 cells | 9/9 cells | 120/234 episodes |

v1 does not meet any of the three specs. The data sits in a small part of the eval area, which matches the default training config. The data itself is valid, so v1 is used as the baseline (before improvement).

---

# 疊杯資料驗證 spec 說明（C）

## 檔案

| 檔案 | 檢查面向 | 內容 |
| --- | --- | --- |
| `object_pose.ttl` | 物體位置 | 藍杯、粉杯的初始位置 |
| `image_augmentation.ttl` | 燈光 | `rect_light` 的亮度與色溫 |
| `object_property.ttl` | 顏色稱呼 | 指令文字用名稱或顏色稱呼物體 |

v1、v2 使用同一組 spec，以便比較改善前後。

## 選值理由

- **範圍**：取評估檔 `eval/cup_stacking_eval.py` 的設定（藍杯、粉杯 ±0.10 m；燈光亮度 2500–8000、色溫 3000–6500 K）。目的是檢查評估時可能出現的條件，訓練資料有沒有涵蓋。
- **位置 4 × 4 格**：每格 5 cm，杯子移動約 5 cm 時，手臂的接近與夾取軌跡就會明顯不同。
- **燈光 3 × 3 格**：暗／中／亮 × 暖／中／冷，確保極端組合也有示範。
- **每格至少 3 筆**：1 筆可能只是偶然，3 筆才代表該區域有重複示範。
- **顏色稱呼每種至少 10 筆**：評估時名稱與顏色稱呼各占 50%，訓練預設只有 1%。ACT 與 Diffusion Policy 不使用文字指令，此項主要記錄資料與評估條件的差異。

## 驗證紀錄

| 版本 | 資料集 | 筆數 | 藍杯 | 粉杯 | 燈光 | 顏色稱呼 |
| --- | --- | --- | --- | --- | --- | --- |
| v1（12/16） | `luikdb/cup-stacking-demos` @ `1e4808fc25e0b6b09c58c139ab3db0b58918cf05` | 70 | 4/16 格 | 3/16 格 | 2/9 格 | 1/70 筆 |
| v2（12/17） | `luikdb/cup-stacking-v2` @ `7f0c9bab2bd6450d6734a881be32f1a80e7e08fc` | 171 | 13/16 格 | 16/16 格 | 9/9 格 | 85/171 筆 |
| v3（12/21） | `luikdb/cup-stacking-v3` @ `029e5dfdd7e017668042cac3684ea3069bb118c3` | 206 | 15/16 格 | 16/16 格 | 9/9 格 | 106/206 筆 |
| v3（12/22） | `luikdb/cup-stacking-v3` @ `463c453835e2f44edb6b7f3459e17838e06ed13b` | 234 | 16/16 格 | 16/16 格 | 9/9 格 | 120/234 筆 |

v1 三項皆未達標，資料集中在評估範圍的一小塊，與訓練預設設定一致。資料本身有效，作為 baseline（改善前）。
---

## Rollout comparison / 測試結果比對

| Item 項目 | Value 結果 |
| --- | --- |
| Policy 模型 | ACT, trained on v2 (`hank8294/act-cup-stacking-v2`) |
| Rollout 測試 | `eval/cup_stacking_eval.py`, seed 42, 50 runs, log `20261218-061809.jsonl` |
| Overall 整體成功率 | 25/50 (50%) |
| In distribution 資料涵蓋內 | 24/40 (60%) |
| Outside coverage 資料涵蓋外 | 1/10 (10%) |
| Name vs color text 名稱 vs 顏色稱呼 | 11/24 vs 14/26 |

All 10 runs outside the coverage had the blue cup in the top-left gap (x 8.80 to 8.95, y 6.53 to 6.58), and 9 of them failed. The success map also shows failures in the cells just below the gap, where v2 has only about 3 episodes. Lighting and color references are fully covered. Success looks lower in dark and warm light, but the sample size per cell is small. ACT does not use the task text, so name and color phrasing give similar results.

Suggestion for v3: add demos with the blue cup in x 8.80 to 8.95, y 6.48 to 6.58, and some extra demos in dark and warm lighting.

資料涵蓋外的 10 次測試，藍杯都落在左上角缺口，其中 9 次失敗；缺口下方只有約 3 筆資料的格子也多半失敗。燈光與顏色稱呼皆完整涵蓋；暗、偏暖燈光下成功率似乎較低，但每格測試次數少，只能視為趨勢。ACT 不使用文字指令，因此名稱與顏色稱呼的成功率相近。v3 建議補藍杯在 x 8.80–8.95、y 6.48–6.58 的示範，並補一些暗、偏暖燈光下的示範。

## Before/after comparison (v2 vs v3) / 改善前後比較

Rollout logs: `docs/group5/v3_experiments/rollout_logs/`, 100 runs per policy (seeds 42 and 43), same eval code.

| Policy | Store | In coverage | Outside coverage | Overall |
| --- | --- | --- | --- | --- |
| ACT v2 (100k) | `cup-stacking-v2` | 45/76 (59%) | 2/24 (8%) | 47/100 |
| ACT v3 (140k) | `cup-stacking-v3b` | 68/100 (68%) | 0/0 | 68/100 |

All 24 outside runs for v2 had the blue cup in the three top-row cells that v2 was missing (x 8.80 to 8.95, y 6.53 to 6.58). v3 filled these cells, so every v3 run is in coverage. The remaining v3 failures are all inside coverage. Our specs check each cup on its own grid, so they cannot see joint gaps such as the two cups starting far apart.

v2 的涵蓋外 24 回合，藍杯全部在 v2 缺少的頂排 3 格（x 8.80 至 8.95、y 6.53 至 6.58）。v3 補滿了這些格子，所以 v3 每一回合都在涵蓋內。v3 剩下的失敗全部在涵蓋內。我們的規格是分開檢查每個杯子，因此看不到組合上的缺口，例如兩杯起始距離很遠的情況。
