# 資料集、環境與執行方式

本題在本機 RTX 3090（`acvlab`）執行。程式在 [day1 目錄](code/experiments/kvquant-jensen-bias/day1/)，設定與固定版本見 `config.json`，判定門檻見 `thresholds.json`，題目選取規則見 [PREREG](code/experiments/kvquant-jensen-bias/day1/PREREG.md)。

## 資料集與模型

| 項目 | 固定版本 | 本機位置 |
|---|---|---|
| Qwen/Qwen2.5-7B-Instruct | `a09a35458c702b33eeacc393d103063234e8bc28` | `HF_HOME=/ssd4/cactus8603/icml/hf_home`（約 15.2 GB） |
| mistralai/Mistral-7B-Instruct-v0.3 | `c170c708c41dac9275d15a8fff4eca08d52bab71`（只取 `model-*.safetensors`，不取 `consolidated.safetensors`） | 同上（約 14.5 GB） |
| WikiText-2 raw（train/validation/test parquet） | `Salesforce/wikitext@b08601e04326c79dfdd32d625aee71d232d685c3` | `/ssd4/cactus8603/icml/dl/kvquant-jensen-bias/data/` |
| C4 en validation 第 0 片 | `allenai/c4@1588ec454efa1a09f29cd18ddd04fe05fc8653a2` | 同上（40 MB） |
| GSM8K main（train/test） | `openai/gsm8k@740312add88f781978c0658806c59bc2815b9866` | 同上 |

下載收據（大小、sha256）在 `data/receipts.json`。needle 題由程式以固定 seed 從 WikiText-2 train 合成，不需另外下載。

## 環境

`/ssd4/cactus8603/icml/envs/kvquant-jensen-bias`（conda-forge Python 3.11；pip：torch 2.5.1+cu124、transformers 4.51.3、accelerate 1.6.0、numpy 1.26.4、pandas 2.2.3、pyarrow 17.0.0、scipy 1.17.1、huggingface_hub 0.36.2、pytest 9.2.0）。`HF_HOME=/ssd4/cactus8603/icml/hf_home`、`TMPDIR=/ssd4/cactus8603/icml/hf_home/tmp`，執行時 `HF_HUB_OFFLINE=1`。

## 怎麼跑

~~~bash
SHA=<凍結 commit>
D=/ssd4/cactus8603/icml/dl/kvquant-jensen-bias/frozen-$SHA
mkdir -p $D && git -C <中樞 clone> archive $SHA topics/kvquant-jensen-bias/code | tar -x -C $D
E=$D/topics/kvquant-jensen-bias/code/experiments/kvquant-jensen-bias/day1
PY=/ssd4/cactus8603/icml/envs/kvquant-jensen-bias/bin/python
CUDA_VISIBLE_DEVICES= $PY -m pytest -q -p no:cacheprovider $E/test_kvsim.py     # CPU 單元測試
$PY $E/prepare_data.py --models                                                 # 下載（CPU）
nohup setsid $PY $E/launch.py --tag day1 --min-free-mib <峰值+2048> --with-smoke \
  > /ssd4/cactus8603/icml/dl/kvquant-jensen-bias/logs/day1-launch.log 2>&1 &
~~~

`launch.py` 經共用鎖佇列（`icml27-compositional-retrieval/codex/retrieval3090/resources.py` 的 `run_queued`，鎖目錄 `/ssd4/cactus8603/icml/dl/retrieval3090/runs/.gpu-locks`）依序跑 Qwen、Mistral，一次只佔一張卡；每個模型先跑 `--smoke` 正確性檢查，通過才跑正式量測。佇列狀態寫在 `<輸出>/day1/queue-<模型>.json`。

## 輸出

`/ssd4/cactus8603/icml/dl/kvquant-jensen-bias/`

- `day1/<模型>/`：`dev_tune.jsonl`、`dev_tune.json`（β、τ 的選擇）、`diag.jsonl`、`ppl.jsonl`、`niah.jsonl`、`gsm8k.jsonl`（逐題）、`progress.jsonl`（每階段秒數與峰值記憶體）。
- `smoke-day1/<模型>/`：smoke 的小輸入輸出與 `smoke_check.json`。
- `day1/aggregate.json`：由 `analyze.py` 產生；**程式審查通過前不執行、不讀**。
- `logs/`：環境建立、下載與 launcher 的 log。

## 補充條件：sink 保 FP（次要，事前登記）

[PREREG_ADDENDUM_sinkfp.md](code/experiments/kvquant-jensen-bias/day1/PREREG_ADDENDUM_sinkfp.md)；程式在 [day1_sinkfp/](code/experiments/kvquant-jensen-bias/day1_sinkfp/)（凍結 `day1/` 的複本加兩個預設關閉的旗標）。執行方式同上，把 `day1` 換成 `day1_sinkfp`：`launch.py --tag day1_sinkfp --min-free-mib 23552 --with-smoke`，輸出在 `day1_sinkfp/<模型>/`。判定與主判定並列，不取代主判定。

[回題目首頁](README.md)
