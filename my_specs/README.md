\# Cup Stacking 資料驗證 spec 說明（C）



本資料夾是 Group 5 疊杯任務的資料驗證 spec，v1、v2 都用同一組 spec 檢查，以便比較改善前後。



| 檔案 | 檢查面向（STAR-Gen） | 內容 |

| --- | --- | --- |

| `object\_pose.ttl` | Object Poses（VB-POSE） | 藍杯、粉杯的初始位置 |

| `image\_augmentation.ttl` | Image Augmentations（V-AUG） | 場景燈光 `rect\_light` 的亮度與色溫 |

| `object\_property.ttl` | Object Properties（S-PROP） | 指令文字用名稱或顏色稱呼物體 |



\## 選值理由



\### 1. 物體位置 `object\_pose.ttl`



| 物體 | x 範圍（m） | y 範圍（m） | 格子 | 每格最少 |

| --- | --- | --- | --- | --- |

| blue\_cup | 8.80 – 9.00 | 6.38 – 6.58 | 4 × 4 | 3 筆 |

| pink\_cup | 9.00 – 9.20 | 6.38 – 6.58 | 4 × 4 | 3 筆 |



\- \*\*範圍\*\*：直接取評估檔 `eval/cup\_stacking\_eval.py` 的設定。藍杯中心 (8.90, 6.48)、粉杯中心 (9.10, 6.48)，兩者都隨機 ±0.10 m。驗證目的是檢查「評估時可能出現的位置，訓練資料有沒有涵蓋」，所以範圍以評估設定為準，而不是以訓練預設設定為準。

\- \*\*4 × 4 格\*\*：20 cm 的範圍切成每格 5 cm。杯子位置相差約 5 cm 時，手臂接近與夾取的軌跡就會明顯不同，因此用 5 cm 當作一格。

\- \*\*每格至少 3 筆\*\*：只要求 1 筆可能只是偶然出現，要求 3 筆才代表該區域有重複的示範。16 格 × 3 筆 = 至少 48 筆，因為初始位置是隨機的，實際約需 100 筆以上才會填滿每格。



\### 2. 燈光 `image\_augmentation.ttl`



| 項目 | 範圍 | 分段 |

| --- | --- | --- |

| 亮度 intensity | 2500 – 8000 | 3 段 |

| 色溫 color temperature | 3000 – 6500 K | 3 段 |

| 每格最少 | 3 筆 | 共 3 × 3 = 9 格 |



\- \*\*範圍\*\*：取評估檔的燈光設定（亮度 2500–8000、色溫 3000–6500 K）。

\- \*\*3 × 3\*\*：區分暗／中／亮與暖／中／冷，確保極端組合（例如又暗又偏暖）也有示範。

\- \*\*每格 3 筆\*\*：與物體位置的標準一致。



\### 3. 顏色稱呼 `object\_property.ttl`



\- 每種稱呼方式至少 \*\*10 筆\*\*：`blue cup` / `blue object`、`pink cup` / `pink object`。

\- 稱呼文字沿用評估檔，不修改。評估檔中名稱與顏色稱呼各占 50%（`reference\_weights`），訓練預設設定中顏色稱呼只占 1%。

\- 註：ACT 與 Diffusion Policy 不使用文字指令，這一項主要用來記錄資料與評估條件的差異。



\## 訓練預設設定與評估設定的差異



| 項目 | 訓練預設（`cup\_stacking\_env\_cfg.py`） | 評估（`eval/cup\_stacking\_eval.py`） |

| --- | --- | --- |

| 藍杯位置 | 中心 (8.95, 6.52)，±0.05 m | 中心 (8.90, 6.48)，±0.10 m |

| 粉杯位置 | 中心 (9.07, 6.43)，+0.02 \~ +0.05 m | 中心 (9.10, 6.48)，±0.10 m |

| 燈光亮度 | 4500 – 5500 | 2500 – 8000 |

| 燈光色溫 | 5300 – 5900 K | 3000 – 6500 K |

| 顏色稱呼比例 | 1% | 50% |



\## 使用方式



```bash

uv run python scripts/store.py ingest --dataset datasets/<HF\_USER>/<repo\_name> \\

&#x20; --name <store\_name> --task HCIS-CupStacking-SingleArm-v0



uv run python scripts/store.py verify --store stores/<store\_name> \\

&#x20; --spec my\_specs/object\_pose.ttl my\_specs/image\_augmentation.ttl my\_specs/object\_property.ttl

```



\## 驗證紀錄



| 版本 | 資料集 | 筆數 | 藍杯 | 粉杯 | 燈光 | 顏色稱呼 |

| --- | --- | --- | --- | --- | --- | --- |

| v1（12/16） | `luikdb/cup-stacking-demos` | 70 | 4/16 格 | 3/16 格 | 2/9 格 | 1/70 筆 |



v1 三項皆未達標，資料集中在評估範圍的一小塊區域，與訓練預設設定一致。v1 資料本身有效，可作為 baseline（改善前）。

