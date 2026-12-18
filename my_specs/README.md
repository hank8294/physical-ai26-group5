\# Cup Stacking Data Verification Specs (Role C)



English version first, Chinese version below.



\## Files



| File | STAR-Gen axis | What it checks |

| --- | --- | --- |

| `object\_pose.ttl` | Object Poses (VB-POSE) | Initial positions of the blue cup and pink cup |

| `image\_augmentation.ttl` | Image Augmentations (V-AUG) | Intensity and color temperature of `rect\_light` |

| `object\_property.ttl` | Object Properties (S-PROP) | Whether the task text refers to objects by name or by color |



The same specs are used for dataset v1 and v2, so the two versions can be compared directly.



\## Why these values



\### Object pose



| Object | x range (m) | y range (m) | Grid | Min episodes per cell |

| --- | --- | --- | --- | --- |

| blue\_cup | 8.80 to 9.00 | 6.38 to 6.58 | 4 x 4 | 3 |

| pink\_cup | 9.00 to 9.20 | 6.38 to 6.58 | 4 x 4 | 3 |



\- Range: taken from `eval/cup\_stacking\_eval.py`. The blue cup is centered at (8.90, 6.48) and the pink cup at (9.10, 6.48), both randomized by ±0.10 m. We want to know whether the training data covers the positions the policy will see at evaluation time, so the range follows the eval file and not the default training config.

\- 4 x 4 grid: each cell is 5 cm. When the cup moves by about 5 cm, the approach and grasp trajectory of the arm changes noticeably.

\- 3 episodes per cell: one episode in a cell could be a coincidence. Three means the region has repeated demonstrations. 16 cells x 3 = 48 episodes at minimum, and since positions are random, about 100+ episodes are needed in practice.



\### Lighting



| Item | Range | Bins |

| --- | --- | --- |

| Intensity | 2500 to 8000 | 3 |

| Color temperature | 3000 to 6500 K | 3 |

| Min episodes per cell | 3 | 9 cells in total |



\- Range: taken from the eval file.

\- 3 x 3 bins: dark, medium, bright crossed with warm, neutral, cool, so extreme combinations are also checked.



\### Color reference



\- At least 10 episodes for each phrase: "blue cup", "blue object", "pink cup", "pink object".

\- The phrases come from the eval file and are not changed. The eval file uses name and color references 50/50, while the default training config uses color references only 1% of the time.

\- Note: ACT and Diffusion Policy do not use the task text, so this check mainly records the gap between the data and the eval conditions.



\## Default training config vs eval file



| Item | Training default (`cup\_stacking\_env\_cfg.py`) | Eval (`eval/cup\_stacking\_eval.py`) |

| --- | --- | --- |

| Blue cup | center (8.95, 6.52), ±0.05 m | center (8.90, 6.48), ±0.10 m |

| Pink cup | center (9.07, 6.43), +0.02 to +0.05 m | center (9.10, 6.48), ±0.10 m |

| Light intensity | 4500 to 5500 | 2500 to 8000 |

| Color temperature | 5300 to 5900 K | 3000 to 6500 K |

| Color reference ratio | 1% | 50% |



\## How to run



&#x20;   uv run python scripts/store.py ingest --dataset datasets/<HF\_USER>/<repo\_name> --name <store\_name> --task HCIS-CupStacking-SingleArm-v0



&#x20;   uv run python scripts/store.py verify --store stores/<store\_name> --spec my\_specs/object\_pose.ttl my\_specs/image\_augmentation.ttl my\_specs/object\_property.ttl



\## Verification log



| Version | Dataset | Episodes | Blue cup | Pink cup | Lighting | Color reference |

| --- | --- | --- | --- | --- | --- | --- |

| v1 (12/16) | `luikdb/cup-stacking-demos` | 70 | 4/16 cells | 3/16 cells | 2/9 cells | 1/70 episodes |



v1 does not meet any of the three specs. The data sits in a small part of the eval area, which matches the default training config. The data itself is valid, so v1 is used as the baseline (before improvement).



\---



\# 疊杯資料驗證 spec 說明（C）



\## 檔案



| 檔案 | 檢查面向 | 內容 |

| --- | --- | --- |

| `object\_pose.ttl` | 物體位置 | 藍杯、粉杯的初始位置 |

| `image\_augmentation.ttl` | 燈光 | `rect\_light` 的亮度與色溫 |

| `object\_property.ttl` | 顏色稱呼 | 指令文字用名稱或顏色稱呼物體 |



v1、v2 使用同一組 spec，以便比較改善前後。



\## 選值理由



\- \*\*範圍\*\*：取評估檔 `eval/cup\_stacking\_eval.py` 的設定（藍杯、粉杯 ±0.10 m；燈光亮度 2500–8000、色溫 3000–6500 K）。目的是檢查評估時可能出現的條件，訓練資料有沒有涵蓋。

\- \*\*位置 4 × 4 格\*\*：每格 5 cm，杯子移動約 5 cm 時，手臂的接近與夾取軌跡就會明顯不同。

\- \*\*燈光 3 × 3 格\*\*：暗／中／亮 × 暖／中／冷，確保極端組合也有示範。

\- \*\*每格至少 3 筆\*\*：1 筆可能只是偶然，3 筆才代表該區域有重複示範。

\- \*\*顏色稱呼每種至少 10 筆\*\*：評估時名稱與顏色稱呼各占 50%，訓練預設只有 1%。ACT 與 Diffusion Policy 不使用文字指令，此項主要記錄資料與評估條件的差異。



\## 驗證紀錄



| 版本 | 資料集 | 筆數 | 藍杯 | 粉杯 | 燈光 | 顏色稱呼 |

| --- | --- | --- | --- | --- | --- | --- |

| v1（12/16） | `luikdb/cup-stacking-demos` | 70 | 4/16 格 | 3/16 格 | 2/9 格 | 1/70 筆 |



v1 三項皆未達標，資料集中在評估範圍的一小塊，與訓練預設設定一致。資料本身有效，作為 baseline（改善前）。

