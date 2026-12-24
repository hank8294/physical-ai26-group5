# Group 5 Cup Stacking｜Glows.ai 環境與交接

**接手時可從 Glows.ai 快照 `snp-n6xw749o` 重建環境。** 原 RTX 4090 VM 已釋放。新 VM 開機後，請依下方步驟確認 CUDA 並試錄疊杯示範。課程專案為 [hank8294/physical-ai26-group5](https://github.com/hank8294/physical-ai26-group5)。

## 從 Glows.ai 快照重建 VM

| 項目 | 設定 |
| --- | --- |
| 快照 | `group5-cup-stacking-verified`（`snp-n6xw749o`，30.25 GB） |

1. 用能看到這份快照的團隊帳號登入。從 **Snapshots → Available** 核對快照名稱與 ID。
2. 進入 **Create New → Pay-as-you-go → GPU**，設定 `Workload Type = All`，選擇組內確認可用的 GPU 和區域。
3. 將開機來源切到 **Snapshot**，選取 `snp-n6xw749o`。確認 `Unit Qty = 1` 和費率後，使用 **Complete Checkout** 建機。
4. 新 VM 顯示 `Running` 後，從 **My Instances → 新 VM → Access** 取得該台 VM 的 SSH 設定。鍵盤遙控和本機資料預覽需在 VNC 桌面開終端機。若沒有 VNC 入口，先依官方說明確認 VM 裡的 VNC 服務和連接埠轉發。 [Glows.ai 快照指南](https://docs.glows.ai/docs/snapshots#using-a-snapshot) · [Glows.ai VNC 與連接埠說明](https://docs.glows.ai/docs/faqs#my-saved-snapshot-had-vnc-but-vnc-is-gone-after-starting-it-again-i-cant-see-the-vnc-port-link-after-creating-an-instance-from-the-snapshot)

```bash
cd "$HOME/projects/physical-ai26-group5"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
git rev-parse --short HEAD
git submodule status
.venv/bin/python -c 'import torch; assert torch.cuda.is_available()'
.venv-sim/bin/python -c 'import torch; assert torch.cuda.is_available()'
test -f datasets/group5/cup-stacking-smoke/meta/info.json
```

確認 CUDA 與舊測試資料可讀後，再跑下方的[疊杯錄製驗收](#疊杯錄製驗收)。若 `Snapshot` 清單未列出指定快照，先核對 GPU、區域及帳號的快照可見性，再考慮從官方映像重建。

## 原 VM 環境紀錄

| 項目 | 設定 |
| --- | --- |
| Glows.ai VM | `group5-cup-stacking`，RTX 4090／TW-03，已 `Terminated` |
| 課程映像 | `img-nlb95mqg`，Ubuntu 24.04、Isaac Sim 5.1.0、Isaac Lab 2.3.2 映像 |
| VM 實測 | NVIDIA 驅動 `580.126.09`，RTX 4090 約 24 GiB VRAM，錄製驗收後根分割區約 35 GiB 可用 |
| 專案位置 | VM 上的 `~/projects/physical-ai26-group5`，驗收時使用 commit `99327bf`、Isaac Lab submodule `4df6560` |
| 模擬環境 | `.venv-sim`，由 `make install-sim` 安裝。錄製、鍵盤操作與 rollout 使用此環境。 |
| 一般環境 | `.venv`，由 `make install-gen` 安裝。資料檢查、LeRobot ACT 訓練與 Hugging Face 上傳使用此環境。 |

### 從官方課程映像重建

若 **RTX 4090／TW-03** 的 `Official → Virtual Machine` 再次出現 `img-nlb95mqg`，也可用這份映像從零重建。下列是原 VM 實際使用的安裝流程。官方 VM 清單在快照調查期間曾空白，建機時須再看目前的清單。環境規格與安裝細節見 [Getting Started](https://github.com/hank8294/physical-ai26-group5/blob/main/docs/getting_started.md#3-step-0-set-up-the-machine)。

```bash
sudo apt-get update
sudo apt-get install -y git curl ffmpeg cmake build-essential libvulkan1 libglu1-mesa libxt6 libx11-6
if ! command -v uv >/dev/null && [ ! -x "$HOME/.local/bin/uv" ]; then
  curl -fsSL https://astral.sh/uv/install.sh | sh
fi
export PATH="$HOME/.local/bin:$PATH" UV_NO_CACHE=1

mkdir -p "$HOME/projects"
cd "$HOME/projects"
git clone https://github.com/hank8294/physical-ai26-group5.git
cd physical-ai26-group5
git checkout --detach 99327bfdbab576536b0250055b45ba6d5448d718
git submodule update --init --recursive
make install-gen
make install-sim
```

原 VM 的一般環境與模擬環境都是 Python `3.11.18`。PyTorch 分別為 `2.7.0+cu126` 和 `2.7.0+cu128`，兩者都能使用 CUDA。

## 疊杯錄製驗收

新 VM 開機後，從專案根目錄以新資料集名稱驗收。`--num_demos 5` 指最多嘗試 5 次。至少要存下一筆成功示範，並確認正面和手腕影片都已寫入。

```bash
cd "$HOME/projects/physical-ai26-group5"
source scripts/sim_env.sh
SMOKE_ID="group5/cup-stacking-rebuild-$(date +%Y%m%d-%H%M%S)"
python scripts/datagen/generate.py \
  --task HCIS-CupStacking-SingleArm-v0 --num_demos 5 --num_envs 1 \
  --seed 42 --device cuda --headless --enable_cameras \
  --record --use_lerobot_recorder --lerobot_dataset_repo_id "$SMOKE_ID"
python -c 'import json,sys; n=json.load(open(sys.argv[1]))["total_episodes"]; print("Saved episodes:", n); assert n >= 1' \
  "datasets/$SMOKE_ID/meta/info.json"
find "datasets/$SMOKE_ID/videos" -type f -name '*.mp4' -print \
  -exec ffprobe -v error -select_streams v:0 -show_entries stream=width,height,nb_frames -of csv=p=0 {} \;
```

### 原 RTX 4090 的錄製結果

| 項目 | 結果 |
| --- | --- |
| 任務與條件 | `HCIS-CupStacking-SingleArm-v0`，state machine，`seed=42`，單一模擬環境，`--headless --enable_cameras` |
| 成功示範 | 完成並保存 **2 筆**，共 **1,190 幀**。原先設定最多 5 次嘗試，達到至少 1 筆成功的驗收條件後正常結束。 |
| 相機 | 用 `ffprobe` 確認正面與手腕影片各為 **640 × 480、1,190 幀**。 |
| 資料集 | `datasets/group5/cup-stacking-smoke/`，LeRobot v3，含 Parquet 與 MP4 |
| 測試紀錄 | `outputs/setup/cup-stacking-smoke.log` |

兩筆示範與測試紀錄已另存本機。原 VM 已驗證相機開啟下的自動錄製及資料寫入。鍵盤遙控、正式覆蓋驗證、ACT 訓練和模型 rollout 仍是組員接手後的工作。

## B｜錄製、檢查與交付資料

從 repo 根目錄載入模擬環境。把 `HF_USER` 改成組員可存取的 Hugging Face 使用者或組織名稱。`--num_demos 100` 指 100 次嘗試，成功筆數以錄製紀錄和 `meta/info.json` 為準。先用這次的兩筆測試資料確認交接流程，再用新名稱收正式資料。

```bash
source scripts/sim_env.sh
export HF_USER='your-hf-namespace'
DATASET_ID="$HF_USER/cup-stacking-v1"

python scripts/datagen/generate.py \
  --task HCIS-CupStacking-SingleArm-v0 --num_demos 100 --num_envs 1 \
  --seed 42 --device cuda --headless --enable_cameras \
  --record --use_lerobot_recorder --lerobot_dataset_repo_id "$DATASET_ID"
```

如果要把人工示範接在同一份 v1 資料後面，等自動錄製結束，再從 **VNC 桌面**的終端機執行。使用同一 Task ID、資料集名稱和預設 60 fps。按 **B** 開始，完成疊杯才按 **N** 保存，失敗按 **R** 丟棄。完成後用 **Ctrl+C** 讓錄製程式正常關閉；分別記下自動和人工錄進去的筆數。

```bash
cd "$HOME/projects/physical-ai26-group5"
source scripts/sim_env.sh
export HF_USER='your-hf-namespace'
DATASET_ID="$HF_USER/cup-stacking-v1"

python scripts/teleop.py \
  --task HCIS-CupStacking-SingleArm-v0 --teleop_device keyboard \
  --device cuda --enable_cameras --num_demos 0 \
  --record --use_lerobot_recorder --resume --lerobot_dataset_repo_id "$DATASET_ID"
```

用一般環境檢查資料。下面第一個指令可以在 VNC 桌面先預覽現有的測試資料。正式資料定版並確認可分享後，再上傳 Hugging Face。

```bash
cd "$HOME/projects/physical-ai26-group5"
source .venv/bin/activate
export HF_USER='your-hf-namespace'
DATASET_ID="$HF_USER/cup-stacking-v1"

lerobot-dataset-viz --repo-id group5/cup-stacking-smoke \
  --root datasets/group5/cup-stacking-smoke --episode-index 0 --num-workers 0

python -c 'import json,sys; print(json.load(open(sys.argv[1]))["total_episodes"])' \
  "datasets/$DATASET_ID/meta/info.json"
hf auth login
hf upload "$DATASET_ID" "datasets/$DATASET_ID" --repo-type dataset
```

交給 C、D：資料集 URL、Hugging Face commit SHA、本機路徑、成功筆數、收集方式比例，以及 seed 和場景設定。收到 C 的補收清單後，保留 v1 原檔，將資料複製到新 ID `cup-stacking-v2` 再補錄。先依缺口調整初始位置的收集條件，更新錄製設定並記下變更。若用 state machine 加錄，可用 `--resume`，並把 `--num_demos` 設成原本已錄筆數加上這輪預計嘗試次數。把 v2 交 C 驗證後，再由 D 開始重訓。詳見 [Data Collection](https://github.com/hank8294/physical-ai26-group5/blob/main/docs/data_collection.md)。

## C｜驗證杯子位置覆蓋與比對 rollout

正式分析時使用 B 交付的 v1 和 v2，各自建立 store。從範本複製 `object_pose.ttl`，依疊杯 task 與評估設定填好藍杯、粉杯的初始位置範圍、網格和每格最低筆數，並把選值理由記下來。相同 spec 用於 v1、v2 的比較。初次試跑時可先用這次存下的兩筆示範。

```bash
cd "$HOME/projects/physical-ai26-group5"
source .venv/bin/activate
python scripts/store.py ingest --dataset datasets/group5/cup-stacking-smoke \
  --task HCIS-CupStacking-SingleArm-v0

export HF_USER='your-hf-namespace'
DATASET_NAME='cup-stacking-v1'
DATASET_ID="$HF_USER/$DATASET_NAME"
SPEC='my_specs/cup_stacking_object_pose.ttl'

mkdir -p my_specs
test -e "$SPEC" || cp specs/cup_stacking/object_pose.ttl "$SPEC"
python scripts/store.py ingest --dataset "datasets/$DATASET_ID" \
  --name "$DATASET_NAME" --task HCIS-CupStacking-SingleArm-v0

# 填完 spec 檔內所有 TODO 後再執行。
python scripts/store.py verify --store "stores/$DATASET_NAME" --spec "$SPEC"
```

D 交付完整 rollout log 後，選與 checkpoint 訓練資料同版的 store。比較 v1、v2 時各跑一次，保留每次的圖與報告。

```bash
ROLLOUT_LOG='outputs/rollout/REPLACE_WITH_ACTUAL_LOG.jsonl'
python scripts/store.py compare --store "stores/$DATASET_NAME" --spec "$SPEC" \
  --rollout-log "$ROLLOUT_LOG"
```

交給 B：缺資料的杯子、桌面格子和建議補收量。交給 A：`stores/$DATASET_NAME/figures/` 的覆蓋圖、`figures/compare/` 的比對圖、涵蓋內外的成功率與樣本數，以及 v1、v2 的前後比較。詳見 [Data Verification](https://github.com/hank8294/physical-ai26-group5/blob/main/docs/data_verification.md)。

## D｜ACT 訓練、rollout 與交付模型結果

在一般環境用本機資料訓練。以下 `1000` steps 是短測設定；可以先把 `DATASET_ID` 改成 `group5/cup-stacking-smoke` 檢查訓練能否讀入。正式訓練請換成 C 驗證後的 v1 或 v2，另訂 `TRAIN_STEPS` 和 `JOB_NAME`，保持兩版的比較設定一致。若要同步 loss 到 W&B，先執行 `wandb login` 並將 `--wandb.enable=false` 改為 `true`。

```bash
cd "$HOME/projects/physical-ai26-group5"
source .venv/bin/activate
export HF_USER='your-hf-namespace'
DATASET_ID="$HF_USER/cup-stacking-v1"
JOB_NAME='act-cup-stacking-v1-short'
TRAIN_STEPS=1000

lerobot-train \
  --dataset.repo_id="$DATASET_ID" --dataset.root="datasets/$DATASET_ID" \
  --policy.type=act --policy.device=cuda \
  --policy.chunk_size=100 --policy.n_action_steps=100 \
  --steps="$TRAIN_STEPS" --save_freq="$TRAIN_STEPS" --seed=42 \
  --output_dir="outputs/train/$JOB_NAME" --job_name="$JOB_NAME" \
  --wandb.enable=false --policy.push_to_hub=false
```

另開終端機載入模擬環境，將 `JOB_NAME` 設為要測的訓練目錄。短測可以先改成 1 回合；依組內甘特圖，正式 v1 與 v2 都跑 50 回合、`seed=42`，沿用相同的 eval 檔和評估參數。

```bash
cd "$HOME/projects/physical-ai26-group5"
source scripts/sim_env.sh
JOB_NAME='act-cup-stacking-v1-short'

python scripts/rollout.py \
  --task=eval/cup_stacking_eval.py --policy_type=lerobot-act \
  --policy_checkpoint_path="outputs/train/$JOB_NAME/checkpoints/last/pretrained_model" \
  --device=cuda --enable_cameras --headless --num_envs=1 \
  --eval_rounds=50 --seed=42
```

交給 C：終端機顯示的 `outputs/rollout/<timestamp>.jsonl` 檔名、對應的資料集版本及 checkpoint。交給 A：loss 曲線、每版成功回合數／總回合數、採用的 seed 和訓練設定，以及最佳 checkpoint 的 Hugging Face 連結。最佳模型可用一般環境的 `hf upload` 上傳實際選中的 `pretrained_model` 目錄。詳見 [LeRobot Training](https://github.com/hank8294/physical-ai26-group5/blob/main/docs/lerobot_training.md) 和 [Rollout](https://github.com/hank8294/physical-ai26-group5/blob/main/docs/rollout.md)。

### 12/16 短測結果（流程驗收）

在共用 VM（Glows.ai `ins-5y4vw7vy`，RTX 4090／TW-03）跑完 D 的完整流程：訓練、存 checkpoint、載入模型、rollout、寫出 jsonl。這次只用來驗證流程，不是 baseline。

| 項目 | 結果 |
| --- | --- |
| 資料集 | `luikdb/cup-test`，2 筆示範、1,190 幀 |
| 訓練 | ACT，`chunk_size=100`、`n_action_steps=100`、batch 8、`lr=1e-5`、`seed=42`，2,000 steps（約 13 epochs），約 4 分 20 秒 |
| Loss | step 100：10.34 → step 2,000：1.02 |
| Checkpoint | VM 上的 `outputs/train/act-cup-test-short/checkpoints/last/pretrained_model`（未上傳） |
| Rollout | `eval/cup_stacking_eval.py`，`seed=42`，1 回合，episode 20 秒 |
| 成功率 | **0/1**（只有 2 筆示範，屬預期結果） |
| Rollout log | VM 上的 `outputs/rollout/20261216-082720.jsonl`，可給 C 試跑 `store.py compare` |

v1（`luikdb/cup-stacking-demos`，70 筆）未通過 C 的涵蓋驗證，因此跳過 v1，baseline 直接用 v2 訓練（12/18 決定）。

### 12/18 v2 ACT baseline

| 項目 | 結果 |
| --- | --- |
| 資料集 | `luikdb/cup-stacking-v2`，171 筆 scripted 示範，101,745 幀，60 fps |
| VM | Glows.ai 快照 `snp-n6xw749o` 新建的 VM，RTX 6000 Ada（48 GB） |
| 訓練設定 | ACT，`chunk_size=100`、`n_action_steps=100`、batch 8、`lr=1e-5`、`seed=42`，100,000 steps（約 7.9 epochs），每 20k 步存 checkpoint |
| 訓練時間 | 1 小時 55 分（約 14.6 step/s） |
| Loss | 20k 0.068 → 40k 0.044 → 60k 0.036 → 80k 0.032 → 100k 0.029 |
| Checkpoint | 100k（`last`）上傳到 Hugging Face `hank8294/act-cup-stacking-v2`（private） |
| 評估 | `eval/cup_stacking_eval.py`，`seed=42`，50 回合，每回合 20 秒，`num_envs=1` |
| **成功率** | **25/50（50%）**，0 回合 aborted |
| Rollout log | `outputs/rollout/20261218-061809.jsonl`（D 本機另有備份），給 C 用 v2 的 store 跑 `store.py compare` |

訓練指令：

```bash
lerobot-train \
  --dataset.repo_id=luikdb/cup-stacking-v2 --dataset.root=datasets/luikdb/cup-stacking-v2 \
  --policy.type=act --policy.device=cuda \
  --policy.chunk_size=100 --policy.n_action_steps=100 \
  --batch_size=8 --steps=100000 --save_freq=20000 --log_freq=200 --seed=42 \
  --output_dir=outputs/train/act-v2-baseline --job_name=act-v2-baseline \
  --wandb.enable=false --policy.push_to_hub=false
```

下一步：C 用這份 rollout log 比對 v2 的涵蓋（v2 的藍杯 16 格中有 3 格未達每格 3 筆），B 依結果補收下一版資料，D 用相同設定重訓並跑同樣的 50 回合評估。

### 12/24 v3 結果

用 v3（234 筆）重訓 ACT，seed 42 和 43 各測 50 回合。v2 也用更新後的評估程式重測，可以直接比較。

| 模型 | 成功率（100 回合） |
| --- | --- |
| ACT v2（171 筆） | 47% |
| **ACT v3（234 筆）** | **68%** |
| ACT v3 子集（171 筆，筆數與 v2 相同） | 75% |
| Diffusion v3（234 筆，補充比較） | 83% |

v2 沒涵蓋的 3 格藍杯位置，成功從 2/24 升到 15/24。剩下的弱點是兩杯相距 30 cm 以上，ACT v3 在這裡只有 4/18。完整結果、圖表、測試紀錄和指令見 [v3 訓練與評估](v3_experiments/README.md)。

## 共用 VM 注意事項

- 錄製、訓練、rollout 共用同一張 GPU。開始正式 GPU 工作前和組員確認時段，並用 `nvidia-smi` 查看現有程序。
- SSH 密碼請從 Glows.ai 的 Access 頁取得。Hugging Face 和 W&B 登入憑證只在 VM 上輸入，GitHub 提交內容保留指令與設定。
- 新 VM 使用按量計費。由 A 確認資料集、模型和紀錄已備份，再用 **Release** 停止 GPU 計費。Release 會清除該台 VM 的本機磁碟。
