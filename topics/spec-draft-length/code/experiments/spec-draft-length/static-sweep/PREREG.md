# PREREG：spec-draft-length 一天量測（靜態 k 掃描 vs 預設 vs 內建自適應）

凍結者：[claude]　凍結時間：見本檔所在 commit（台北時間記在 `killtests/SUBMITTED.log`）。
程式：本資料夾 `prepare_prompts.py`、`run_sweep.py`、`launch.py`、`analyze.py`、`config.json`。分析腳本：`analyze.py`。

## 1. 堆疊與硬體

- llama.cpp `279ba5e94eafd82b0ef120dcfae8ba09af4ddc12`（master，2026-12-09），CUDA 12.4、`-DCMAKE_CUDA_ARCHITECTURES=86`、Release。
- `llama-server --spec-type draft-simple（僅推測條件）-ngl 99 -fa on -c 4096 -np 1 -t 8 --seed 0`；draft `-ngld 99`。每個（setting, repeat, condition）重開一個 server，先做一次丟棄的暖機請求（32 token）。
- 請求：`/apply-template` 套模型內建 chat template → `/completion`，`n_predict=256`、`temperature=0`、`top_k=1`、`seed=0`、`cache_prompt=false`。batch 1、依序。
- GPU：本機 RTX 3090（共用卡），經中樞排隊機制 `run_queued` 取得，整個工作在同一張卡上跑完。GPU 型號、SM／記憶體時脈、使用率、功耗、throttle 原因與卡上其他程序，於每個條件前後（server 未啟動時）各取 3 次樣本；每個請求前記卡上其他程序。

## 2. 模型（HF repo＠revision；檔名）

| setting | family | target | draft |
|---|---|---|---|
| qwen_q4km | qwen2.5 | `Qwen/Qwen2.5-7B-Instruct-GGUF@bb5d59e06d9551d752d08b292a50eb208b07ab1f` q4_k_m（2 分片） | `Qwen/Qwen2.5-0.5B-Instruct-GGUF@9217f5db79a29953eb74d5343926648285ec7e67` q8_0 |
| qwen_q8 | qwen2.5 | 同上 q8_0（3 分片） | 同上 |
| llama_q4km | llama3 | `bartowski/Meta-Llama-3.1-8B-Instruct-GGUF@bf5b95e96dac0462e2a09145ec66cae9a3f12067` Q4_K_M | `bartowski/Llama-3.2-1B-Instruct-GGUF@067b946cf014b7c697f3654f621d577a3e3afd1c` Q8_0 |
| llama_q8 | llama3 | 同上 Q8_0 | 同上 |

檔案 sha256 見 RUN.md（HF LFS blob 名即 sha256）。

## 3. 資料與題目選取

`prepare_prompts.py --n 15 --seed 20261209` → `prompts_n15.jsonl`（sha256 `d4a2a4bb5b93b11c35e9f9bebbe1dfd12f3ae001454c27e8878ace7f8a340269`），共 45 題（smoke 實測後由 20 題降為 15 題以守 10 GPU-h 預算）：
- prose：`HuggingFaceH4/mt_bench_prompts@e3a795c5…` 的第一輪，類別 writing/roleplay/humanities/stem（40 題中依 `random.Random("20261209-prose")` 抽 15）。
- code：`openai/openai_humaneval@7dce6050…` test，抽 15 題，提示「Complete the following Python function…」。
- math：`openai/gsm8k@740312ad…` main/test，抽 15 題，加「step by step，最後以 #### 給答案」。

## 4. 條件（config.json）

`none`；`k1`…`k10`（`--spec-draft-n-max k --spec-draft-n-min 0 --spec-draft-p-min 0`）；`pmin50_n16`、`pmin75_n16`、`pmin90_n16`（`n_max=16`，`p_min`＝0.5／0.75／0.9）。
- **預設**＝`k3`（此 commit 的 `common_params_speculative_draft` 預設：n_max=3, n_min=0, p_min=0）。
- **舊預設**＝`pmin75_n16`（#23269 前：n_max=16, p_min=0.75）。
- **靜態集合**＝k1..k10；**內建自適應**＝三個 p_min 條件。
- 重複 2 次；每次重複內條件順序以 `random.Random(f"20261209-{setting}-{rep}")` 打亂。settings 依序 qwen_q4km、llama_q4km、qwen_q8、llama_q8。

## 5. 指標

- 速度 tok/s＝Σ predicted_n ／ Σ predicted_ms（llama.cpp 自報的生成階段，不含 prompt 處理），在一個（setting, task）格的 15 題上合併，再對重複取平均。
- 接受長度＝Σ predicted_n ／ Σ(predicted_n − draft_n_accepted)（每次 target 前向產出的 token 數；與硬體無關）；每 token target 前向次數＝其倒數；draft 接受率＝accepted／draft_n。
- regret(c, 格)＝1 − speed(c)／max_{k∈靜態} speed(k)。
- 重複差 spread(c, 格)＝(max−min)/mean（兩次重複）。

## 6. 判定（analyze.py 機械輸出）

一個 regret 只有在 ≥ 門檻，且 > 2 × max(spread(該條件), spread(最佳靜態 k)) 時才「計入」。

- **P1 現象**：在 Q4_K_M 的設定中，預設 `k3` 的 regret 計入（門檻 15%）的任務數 ≥2（共 3 類），且成立的家族數 ≥2。
- **P2 訊號（最佳 k 隨設定改變）**：k* ＝ argmin_k max_格 regret(k)（12 格）；k* 的 regret 計入（門檻 5%）的格數 ≥2。
- **KILL**：max_格 regret(k*) < 5%（單一全域 k 在所有格都在 5% 內；只看點估計）。
- **GO**＝P1 且 P2 且非 KILL；其他＝**GRAY**。
- **計時可靠性**：所有（格、條件）重複差的中位數 >10% → 標「計時不可靠」，結論需改用接受長度等硬體無關量並重跑。
- **汙染敏感度**：條件前（server 未啟動）或後（server 已停）的 3 次使用率樣本中位數 >20% → 該 run 標為汙染（只佔記憶體的其他程序在這台機器上一直存在，照記但不算汙染）；另外輸出排除汙染 run 的判定（只當敏感度分析，主判定用全部 run）。
- **暫定規則**：若汙染 run 超過一半，或「計時不可靠」成立，主判定一律標為**暫定**；GO 必須在低負載時段重跑（至少 Q4_K_M 兩個 setting、條件 none/k1..k10/預設）確認後才算數。接受長度與每 token target 前向次數不受共用卡影響，照常報告。

次要（只描述）：
- Q8_0 上 P1 是否也成立（失效是否量化專屬）。
- 舊預設與三個 p_min 條件相對最佳靜態的 regret。
- **H 空間代理**：同一格內，在一次重複上逐題選最佳靜態 k、在另一次重複上評估（雙向平均），相對「逐格選 k」的增益。H ≥10% 出現在 ≥2 類任務＝題間異質性足以支撐自適應。它不含題內異質性，也不是合法的線上策略。
- 正確性檢查：各條件輸出與 `none` 完全相同的題目比例（greedy 推測解碼應近乎無損；量化的批次數值差可能造成少量分歧）。

現象／訊號／空間對應：現象＝P1；訊號＝P2（非 KILL）；空間＝H 與自適應 regret。

## 7. 資源

預估：每條件 45 題 ×≤256 token；14 條件 × 2 重複 × 4 settings＝112 次 server 啟動，約 4.2 分鐘／次 → 約 8 GPU-h。`config.json` 的 `max_hours=9.0`：工作開始 9 小時後不再啟動新條件（已在跑的條件跑完），被略過的條件記為 `budget_stop`。settings 的順序讓 Q4_K_M（主判定）先完成。

## 修改紀錄

- [claude] 2026-12-09 凍結前只跑了 smoke（每類 1–2 題、少數條件），只看 exit code、記憶體與吞吐 log，未看主判準彙整。
