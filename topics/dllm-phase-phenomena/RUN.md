# 資料集、環境與執行方式

本題在本機 3090（`acvlab`）執行。程式在 [code/experiments/dllm-phase-phenomena/day1](code/experiments/dllm-phase-phenomena/day1/)；資料、模型、環境與輸出不進版控，位置如下。

## 資料集與模型

- GSM8K main/test 與 train（train 只供 smoke），`openai/gsm8k@740312add88f781978c0658806c59bc2815b9866`，放在 `/ssd4/cactus8603/icml/dl/dllm-phase-phenomena/data/gsm8k-740312a/main/`。SHA256 寫在 `config.json`。主判準題目：依 `SHA256("dllm-phase-phenomena-day1:" + doc_id)` 排序取前 200 題，清單是 `items_gsm8k.json`。
- `GSAI-ML/LLaDA-8B-Instruct@08b83a6feb34df1a6011b80c3c00c7563e963b07`（約 16 GB）與 `Dream-org/Dream-v0-Instruct-7B@05334cb9faaf763692dcf9d8737c642be2b2a6ae`（約 15 GB），BF16，下載到中樞 `HF_HOME=/ssd4/cactus8603/icml/hf_home`。執行時設 `HF_HUB_OFFLINE=1`。
- 平台：實驗室 C4 程式 `ming053l/C4-dLLM@03efea6a400a513b9830d959ed9df80c07c21694`，未修改，clone 在 `/ssd4/cactus8603/icml/dl/dllm-phase-phenomena/third_party/C4-dLLM`。

## 環境

`/ssd4/cactus8603/icml/envs/dllm-phase-phenomena`：conda-forge 的 Python 3.10，pip 安裝 C4 `requirements.txt` 的版本——torch 2.7.1+cu126、transformers 4.46.3、datasets 2.17.1、numpy 1.22.4，另有 accelerate、pandas、pyarrow。沒有安裝 flash-attn，所以 LLaDA 與 Dream 都走 `F.scaled_dot_product_attention`。

## 怎麼跑

~~~bash
cd topics/dllm-phase-phenomena/code/experiments/dllm-phase-phenomena/day1
E=/ssd4/cactus8603/icml/envs/dllm-phase-phenomena/bin/python
$E make_items.py                 # 重建題目清單（應與 commit 的 items_gsm8k.json 相同）
$E -m unittest test_day1         # CPU 測試：批次實作與 C4 等價、P1 判讀邏輯
# GPU：經中樞共用排隊（gpu_queue.run_queued，lock 在 dl/retrieval3090/runs/.gpu-locks），先 LLaDA 再 Dream
setsid nohup $E launch.py --models llada,dream --min-free-mib 22528 \
  > /ssd4/cactus8603/icml/dl/dllm-phase-phenomena/day1/launch.log 2>&1 &
# 獨立審查通過後才跑
$E analyze.py
~~~

## 輸出位置

- `/ssd4/cactus8603/icml/dl/dllm-phase-phenomena/day1/<model>/<arm>/items.jsonl`：每題一行（token、文字、評分、NFE、時間）。
- `…/<model>/<arm>/traj/<doc_id>.pt`：每步的遮罩狀態、argmax、信心。
- `…/<model>/B8/diag_padding.jsonl`、`equivalence_gate.json`：補齊分解與實作等價檢查。
- `…/<model>/arm_log.jsonl`、`run_meta_*.json`：每個 arm 的狀態、秒數、峰值記憶體。
- `…/day1/run_<model>.log`、`launch.log`、`queue/<model>.json`：執行紀錄與排隊狀態。
- `…/day1/verdict_day1.json`：判讀腳本輸出（審查後才產生）。
- smoke（GSM8K train 前 8 題，與主判準同一個 GPU lease，先跑並由 `check_smoke.py` 把關）在 `/ssd4/cactus8603/icml/dl/dllm-phase-phenomena/smoke/`。

GPU 送件與完成都登記在中樞 `killtests/SUBMITTED.log`。

[回題目首頁](README.md)

## 記憶體保留量調整與 OOM 把關（2026-12-10 07:35，[claude]；plumbing only; no experiment change）

原本 `--min-free-mib 22528` 排了 7 小時等不到卡。實測峰值後改為 **`--min-free-mib 22302`**，凍結程式（`6f7382a`）不變，改從 `dl/dllm-phase-phenomena/frozen-6f7382a/`（`git archive` 的副本）執行。

- 量法：凍結的 `run_day1.py` 函式在截斷成 2、4、8 層的 LLaDA／Dream 上跑 A、R、B8、E（GSM8K train 題目，prompt 長度 181–197，不短於 200 題 test 的最長 prompt 181），以 nvidia-smi 量 process 峰值，按層數線性外推。輸出只有記憶體數字（`dl/dllm-phase-phenomena/vram_probe/trunc/`），arm 輸出未讀即刪。
- 外推峰值（nvidia-smi，含 CUDA context，B8 最大）：LLaDA 約 20.8 GB、Dream 約 20.7 GB。保留量 = 20766 + 1536 = 22302 MiB。
- **OOM 把關**：`run_day1.py` 會把 arm 的例外（含 CUDA OOM）記成 `arm_log.jsonl` 的 `"error: ..."` 然後 exit 0。新增 `run_checked.py`（啟動時包住凍結的 `run_day1.py`，不改它）：跑完後只掃這次新增的 `arm_log` 行，有 `error` 就印出並以 1 結束，佇列狀態變成 `failed`。`launch_checked.py` = `launch.py`，只把正式量測那一步換成 `run_checked.py`。
- OOM 後重跑同一指令即可：`items.jsonl` 逐題 fsync，已完成的題目會跳過，從斷點續跑。

~~~bash
D=/ssd4/cactus8603/icml/dl/dllm-phase-phenomena/frozen-6f7382a/topics/dllm-phase-phenomena/code/experiments/dllm-phase-phenomena/day1
cd $D && setsid nohup /ssd4/cactus8603/icml/envs/dllm-phase-phenomena/bin/python launch_checked.py --models llada,dream --min-free-mib 22302 \
  >> /ssd4/cactus8603/icml/dl/dllm-phase-phenomena/day1/launch.log 2>&1 &
~~~
