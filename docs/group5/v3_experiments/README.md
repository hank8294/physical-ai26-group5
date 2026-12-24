# v3 訓練與評估（D，12/23–12/24）

主軸是 ACT 從 v2 到 v3 的改進過程，Diffusion Policy 是用同一份 v3 資料做的補充比較。

**結論：補上 v2 缺的位置後，ACT 成功率從 47% 升到 68%。示範筆數和訓練步數都與 v2 相同時也有 75%，所以進步來自資料內容，不是筆數。**

## 主要結果

`eval/cup_stacking_eval.py`，seed 42 和 43 各 50 回合，每回合 20 秒，repo commit `e41c03b`。同一個 seed 下，所有模型的杯子位置和燈光完全相同。成功的定義是藍杯在 x、y 兩個方向都距粉杯 2 cm 以內，且高出 8–10 cm。

| 模型 | 訓練資料 | 步數 | seed 42 | seed 43 | 合計（95% 信賴區間） | 和 ACT v2 比 |
| --- | --- | --- | --- | --- | --- | --- |
| ACT v2 | v2，171 筆 | 100k | 23/50 | 24/50 | 47%（38–57%） | |
| **ACT v3** | v3，234 筆 | 140k | 34/50 | 34/50 | **68%（58–76%）** | p = 0.0015 |
| ACT v3 子集 | v3 的 171 筆 | 100k | 36/50 | 39/50 | 75%（66–82%） | p = 0.0002 |
| Diffusion v3（補充） | v3，234 筆 | 65k | 43/50 | 40/50 | 83%（74–89%） | p < 0.001 |

p 值是逐回合配對的 McNemar 檢定，沒有做多重比較校正。ACT v3 與子集的差距還分不出高下（p = 0.30）；Diffusion 優於 ACT v3（p = 0.004），與子集分不出高下（p = 0.18）。

v2 在 12/18 用舊版評估程式測得 25/50。這裡改用含 `969c40f`（關節阻尼與錄製一致）和 `46249f8`（rollout seed）修正的版本重測，和 v3 比較請用這裡的數字。

![各模型成功率](figures/fig1_success_by_model.png)

## 進步來自哪裡

v2 的藍杯有 3 格示範不足（x 8.80–8.95、y 6.53–6.58），v3 補滿了。同一批測試回合依位置分開看：

| 藍杯起始位置 | ACT v2 | ACT v3 | ACT v3 子集 | Diffusion v3 |
| --- | --- | --- | --- | --- |
| v2 沒涵蓋的 3 格 | 2/24 | 15/24 | 22/24 | 18/24 |
| 其他位置 | 45/76 | 53/76 | 53/76 | 65/76 |

![v2 缺口內外的成功率](figures/fig5_success_in_v2_gap.png)

### 171 筆對照組怎麼選

v3 是 v2 的 171 筆加上 63 筆新錄的。對照組保留全部 63 筆新資料，再從 v2 的 171 筆隨機抽 108 筆（numpy，seed 42），總數和 v2 相同，也同樣訓練 100k 步。抽完後每個杯子位置格和燈光格仍至少有 5 筆。

這不是 v3 的等比例抽樣，因此能說明「換成對的資料有用」，不能說明「171 筆比 234 筆好」。`make_sub171_dataset.py` 會產生只含這 171 筆的資料夾（不含影片），可以直接 `store.py ingest`。

## 還剩下的缺口：兩杯離得遠

每個杯子單獨看，v3 的格子全部達標，但兩杯起始距離 30 cm 以上的示範只有 5 筆（2%），測試卻有 18% 的回合落在這裡。

| 兩杯距離 | v3 示範 | ACT v2 | ACT v3 | ACT v3 子集 | Diffusion v3 |
| --- | --- | --- | --- | --- | --- |
| 小於 20 cm | 121 | 26/36 | 31/36 | 26/36 | 35/36 |
| 20–26 cm | 71 | 14/26 | 19/26 | 22/26 | 24/26 |
| 26–30 cm | 37 | 6/20 | 14/20 | 15/20 | 14/20 |
| 30 cm 以上 | 5 | 1/18 | 4/18 | 12/18 | 10/18 |

![兩杯距離與成功率](figures/fig2_success_by_cup_distance.png)

`scripts/find_gaps.py` 會檢查所有兩兩因素的組合，列出示範不足又常失敗的區域，並可提出下一批要錄的起始位置：

```bash
python scripts/find_gaps.py --dataset datasets/luikdb/cup-stacking-v3 \
  --spec my_specs/object_pose.ttl my_specs/image_augmentation.ttl \
  --rollout docs/group5/v3_experiments/rollout_logs/act-v3-140k_seed42.jsonl \
            docs/group5/v3_experiments/rollout_logs/act-v3-140k_seed43.jsonl \
  --propose 60 --output outputs/gaps.json
```

如果要再補一輪資料，優先補兩杯相距 26 cm 以上的示範。

## ACT 的其他實驗

都用 seed 42，50 回合。

| 訓練步數 | 20k | 60k | 100k | 140k |
| --- | --- | --- | --- | --- |
| 成功 | 17/50 | 31/50 | 31/50 | 34/50 |

| 每次預測後執行的步數（140k 模型） | 25 | 50 | 100 |
| --- | --- | --- | --- |
| 成功 | 9/50 | 26/50 | 34/50 |

60k 步之後看不出明顯進步。較常重新預測沒有變好，25 步明顯較差，所以維持 100 步。

![訓練步數與執行步數](figures/fig3_act_ablations.png)

v2 和 v3 的 ACT loss 曲線幾乎相同，成功率卻差了 21 個百分點，所以不能只看 loss 選模型。

![Loss 曲線](figures/fig4_training_loss.png)

## 失敗類型

重跑 seed 42 的部分回合並錄影，依杯子位置紀錄分類：

| 結果 | ACT v3（19 段） | Diffusion v3（10 段） |
| --- | --- | --- |
| 藍杯沒有抓起來 | 9 | 0 |
| 抓起來但沒放準 | 4 | 3 |
| 成功 | 6 | 7 |

這些回合大多是挑失敗的重跑，而且 29 段中有 13 段和正式測試的結果不同，所以只能看失敗類型，**不能拿來算成功率**。

## 訓練設定

LeRobot 0.4.4，RTX 6000 Ada，資料集 `luikdb/cup-stacking-v3` @ `463c453835e2f44edb6b7f3459e17838e06ed13b`（234 筆，141,210 幀）。v3 用 140k 步，讓 epoch 數（約 7.9）和 v2 的 100k 步相同。

```bash
# ACT v3：2 小時 43 分
lerobot-train \
  --dataset.repo_id=luikdb/cup-stacking-v3 --dataset.root=datasets/luikdb/cup-stacking-v3 \
  --policy.type=act --policy.device=cuda \
  --policy.chunk_size=100 --policy.n_action_steps=100 \
  --batch_size=8 --steps=140000 --save_freq=20000 --log_freq=200 --seed=42 \
  --output_dir=outputs/train/act-v3 --job_name=act-v3 \
  --wandb.enable=false --policy.push_to_hub=false

# 評估；改變執行步數時加上 --policy_action_horizon=50 或 25
python scripts/rollout.py \
  --task=eval/cup_stacking_eval.py --policy_type=lerobot-act \
  --policy_checkpoint_path=outputs/train/act-v3/checkpoints/140000/pretrained_model \
  --device=cuda --enable_cameras --headless --num_envs=1 --eval_rounds=50 --seed=42
```

- **171 筆子集**：同上，`--steps=100000`，加上 `--dataset.episodes`（清單在 `scripts/experiments-v3.sh`），1 小時 57 分。
- **Diffusion**：batch 32、65k 步、bf16、完整解析度、`horizon=64`、`n_action_steps=32`、DDIM 10 步，6 小時 53 分。完整指令在 `scripts/train-diffusion-v3.sh`；評估時 `--policy_type=lerobot-diffusion`。

## 模型

都在 Hugging Face，三個 v3 模型目前是 private，交件前會公開最終採用的模型。

| 模型 | 位置 |
| --- | --- |
| ACT v2 | `hank8294/act-cup-stacking-v2` |
| ACT v3 | `hank8294/act-cup-stacking-v3` |
| ACT v3 子集 | `hank8294/act-cup-stacking-v3-sub171` |
| Diffusion v3 | `hank8294/diffusion-cup-stacking-v3` |

## 檔案

| 檔案 | 內容 |
| --- | --- |
| `rollout_logs/` | 13 份正式測試紀錄，檔名是模型和 seed。`exec50`、`exec25` 的檔頭和 `act-v3-140k_seed42` 相同，只能靠檔名分辨 |
| `rollout_results.csv` | 上面 13 份紀錄合併成的逐回合表，1 是成功 |
| `loss-all-runs.csv` | 四次訓練的 loss |
| `failure-types-seed42-replay.csv` | 重跑錄影的失敗分類 |
| `figures/` | 圖、`make_figures.py`，以及合併測試紀錄的 `build_results_csv.py` |
| `scripts/` | 當時在 VM 上執行的腳本，保留作紀錄，路徑是寫死的 |

給 C：v2 的紀錄請對 v2 的 store，其他對 v3 的 store。v3 每格都達標，所以 v3 的回合全部算「涵蓋內」，涵蓋內外的比較要看 v2。
