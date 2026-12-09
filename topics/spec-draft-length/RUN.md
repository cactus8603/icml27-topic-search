# 資料集、環境與執行方式

## 位置（不進版控）

| 項目 | 路徑 |
|---|---|
| 輸出根目錄 | `/ssd4/cactus8603/icml/dl/spec-draft-length/` |
| llama.cpp 原始碼與 build | `third_party/llama.cpp`（commit `279ba5e94eafd82b0ef120dcfae8ba09af4ddc12`，2026-12-09 master），build log `third_party/build.log` |
| 題目檔 | `data/prompts_n15.jsonl`（sha256 `d4a2a4bb…0269`）；`data/prompts.jsonl` 是 20 題版，未使用 |
| 主實驗輸出 | `runs/static-sweep-v1/`：`events.jsonl`（每請求一列＋每條件快照）、`server_logs/`、`queue_state.json` |
| 啟動 log | `logs/static-sweep-v1.launch.log` |
| smoke | `smoke1/`（未加 `--spec-type`，推測未生效，作廢）、`smoke2/` |
| conda 環境 | `/ssd4/cactus8603/icml/envs/spec-draft-length`（Python 3.11.18；requests 2.34.2、datasets 5.2.0、huggingface_hub 2.6.0、numpy 2.4.6、pandas 3.1.2；conda-forge） |
| 模型 | `HF_HOME=/ssd4/cactus8603/icml/hf_home`（下列 GGUF，約 28.2 GB） |

## 模型檔（HF LFS sha256）

| 檔 | sha256 |
|---|---|
| Qwen/Qwen2.5-7B-Instruct-GGUF@bb5d59e qwen2.5-7b-instruct-q4_k_m-0000{1,2}-of-00002 | `dfce12e3…80db`、`539cf93f…3d72a` |
| 同上 q8_0-0000{1,2,3}-of-00003 | `26e30cb4…b0f0`、`e93856ce…287d`、`8f29c0e4…6e44` |
| Qwen/Qwen2.5-0.5B-Instruct-GGUF@9217f5d qwen2.5-0.5b-instruct-q8_0 | `ca59ca7f13d0e15a8cfa77bd17e65d24f6844b554a7b6c12e07a5f89ff76844e` |
| bartowski/Meta-Llama-3.1-8B-Instruct-GGUF@bf5b95e Q4_K_M | `7b064f5842bf9532c91456deda288a1b672397a54fa729aa665952863033557c` |
| 同上 Q8_0 | `9da71c45c90a821809821244d4971e5e5dfad7eb091f0b8ff0546392393b6283` |
| bartowski/Llama-3.2-1B-Instruct-GGUF@067b946 Q8_0 | `432f310a77f4650a88d0fd59ecdd7cebed8d684bafea53cbff0473542964f0c3` |

完整 sha 可由 `readlink` HF cache 的 snapshot 連結取得（blob 檔名即 sha256）。

## 建置

```
cd third_party/llama.cpp   # git checkout 279ba5e
PATH=/usr/local/cuda-12.4/bin:$PATH CUDACXX=/usr/local/cuda-12.4/bin/nvcc \
cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_TESTS=OFF
cmake --build build -j 32 --target llama-server llama-cli llama-speculative-simple llama-bench
```

## 執行

程式在 `code/experiments/spec-draft-length/static-sweep/`。

```
E=/ssd4/cactus8603/icml/envs/spec-draft-length/bin/python
$E -I prepare_prompts.py --n 15 --out /ssd4/cactus8603/icml/dl/spec-draft-length/data/prompts_n15.jsonl
# 經共用 GPU 排隊（run_queued，lock_dir=dl/retrieval3090/runs/.gpu-locks，max util 20%）
$E -I launch.py --out /ssd4/cactus8603/icml/dl/spec-draft-length/runs/static-sweep-v1 --min-free-mib 14336 -- --config config.json
# 審查通過後才跑：
$E -I analyze.py --config config.json --events <out>/events.jsonl --out <out>/results/summary
```

`run_sweep.py` 可續跑：已有 `cond_done` 的（setting, repeat, condition）會跳過。

## 硬體與共用卡

- 7 張 RTX 3090（實際看得到 6 張），driver 550.163.01，CUDA 12.4，SM 最高 2100 MHz。實驗室共用；smoke 時每張卡都有其他使用者的程序，使用率常在 80–100%。排隊只保證「開始時」使用率 ≤20%，之後別人的負載仍可能上來，所以每個條件前後都記快照，分析時標為汙染並做敏感度分析（見 PREREG §6）。
- 峰值記憶體估計：Llama-3.1-8B Q8_0（8.5 GB）＋1B draft（1.3 GB）＋KV／計算緩衝 ≈ 11.5 GB；`min_free_mib=14336`（＋2 GB 餘裕）。容器內 nvidia-smi 看不到我們自己的 server 程序，因此「卡上其他程序」清單即其他使用者。
