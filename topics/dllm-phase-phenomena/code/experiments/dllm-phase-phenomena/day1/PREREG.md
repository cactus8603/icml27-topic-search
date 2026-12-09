# dLLM 相位現象：一天量測預先登記（day1）

[claude] 2026-12-09，台北時間。凍結範圍是本目錄全部檔案（`config.json`、`items_gsm8k.json`、`run_day1.py`、`decoding.py`、`analyze.py`、`gpu_queue.py`、`launch.py`）。凍結的 commit 記在本檔「凍結紀錄」。凍結前沒有任何主判準結果。smoke 只用 GSM8K **train** 的前 8 題，在主判準執行的**同一個 GPU lease 內**先跑（輸出到另一個目錄）；`check_smoke.py` 確認每個 arm 狀態都是 ok 才接著跑主判準，否則整個工作停下。smoke 只看耗時、記憶體與程式檢查，不解析分數。（原本獨立排隊的 smoke 因共用 3090 長時間沒有空卡而取消，改成這個方式，避免排兩次隊。）

## 問題

在 LLaDA 與 Dream 的現役半自迴歸區塊解碼下，量兩個現象有多大、夠不夠穩：

- **P1 區塊相位弱點**（F6 種子 S1、AB 卡 2、C-S2）：門檻式加速取樣器的「致錯 commit」是否集中在區塊內某些相位。
- **P2 批次與精度不變性**（DE 卡 C，Fast-dLLM #39）：同一取樣器、同一批題目，batch 1 對 batch 8、bf16 注意力對 fp32 注意力，答案翻轉多少、準確率差多少；在確定性設定下是否仍然存在。
- **P3 層敏感度**（AB 卡 3）不在本次預算內，列為下一步。

## 平台與模型

- 程式平台：實驗室的 C4（[ming053l/C4-dLLM](https://github.com/ming053l/C4-dLLM)）固定在 `03efea6a400a513b9830d959ed9df80c07c21694`，未修改，放在 `dl/dllm-phase-phenomena/third_party/C4-dLLM`。單筆解碼一律呼叫 C4 的 `c4.decode.generate`；我們只加了每步紀錄的 hook（C4 的 `traj_recorder` 介面）。
- 模型：`GSAI-ML/LLaDA-8B-Instruct@08b83a6feb34df1a6011b80c3c00c7563e963b07`、`Dream-org/Dream-v0-Instruct-7B@05334cb9faaf763692dcf9d8737c642be2b2a6ae`，BF16 權重，`trust_remote_code` 讀同一 revision 的模型程式。
- 環境：`/ssd4/cactus8603/icml/envs/dllm-phase-phenomena`（Python 3.10，torch 2.7.1，transformers 4.46.3，datasets 2.17.1，numpy 1.22.4，即 C4 `requirements.txt` 的版本）。
- 確定性設定（所有 arm 都開）：`torch.use_deterministic_algorithms(True, warn_only=True)`、`CUBLAS_WORKSPACE_CONFIG=:4096:8`、cuDNN deterministic、關閉 TF32。BF16 GEMM 的 reduced-precision reduction 維持 PyTorch 預設。

## 資料與題目選取

- GSM8K main/test，`openai/gsm8k@740312add88f781978c0658806c59bc2815b9866`，parquet SHA256 `ee7b8da9…4f59`（全值在 `config.json`）。
- `doc_id` 為 parquet 原順序的 0-based 列號。依 `SHA256("dllm-phase-phenomena-day1:" + doc_id)` 排序，取前 200 題（`items_gsm8k.json`，由 `make_items.py` 產生）。較小的 arm 取同一順序的前綴。
- 提示與評分沿用 C4：`Q: …\nA: Let's think step by step.` 外加模型的 chat template；答案取尾段最後一個數字，與 `####` 參考答案字串比對（`c4.grading.grade("gsm8k")`）。
- MATH-500、HumanEval 不在本次預算內，列為下一步。

## 解碼 arm（每個模型都跑，同一批 200 題）

共同形狀：生成長度 256、步數 256、temperature 0（argmax）。

| arm | 內容 | 題數 |
|---|---|---|
| A | 門檻取樣器：C4 `CCTCConfig(tau=0.9, mode="off", final_block=True)`、無 CVEE、區塊 32、batch 1。等同 Fast-dLLM 的信心門檻規則（每步至少 commit 排程的 top-1，另加信心 ≥0.9 的所有位置） | 200 |
| R | 參考完整解碼：C4 兩個 gate 都關，區塊 32，每步 1 個 token | 200 |
| B8 | A 的取樣器，左補齊成 batch 8（依選取順序每 8 題一批），帶 attention mask。LLaDA 用其模型程式的 2-D `attention_mask`（擋補齊的 key）；Dream 依其 `generation_utils` 讓位置跳過補齊，4-D mask 只擋補齊的 key（`generation_utils` 也擋補齊的 query，會產生全 False 的列，SDPA 會輸出 NaN；真實列看到的 mask 相同） | 200 |
| E | A，但所有 `scaled_dot_product_attention` 以 fp32 計算 | 200 |
| Arep | A 重跑一次（確定性檢查） | 前 40 |

執行順序：每個模型依 A → R → B8 → E → Arep；先 LLaDA、後 Dream，一次一個 GPU 工作。

**自動檢查**（不通過就停掉該 arm，其他 arm 照跑，記入 `arm_log.jsonl`，不放寬）：
1. B8 開跑前，用我們的批次實作以 batch 1 重跑前 4 題，最終 token 必須與 A 完全相同（實作等價）。
2. 單筆 arm 由紀錄重建的最終 token 解碼後，必須與 C4 回傳的文字相同。
3. E 必須確實呼叫到 fp32 注意力（模型若繞過 `F.scaled_dot_product_attention` 就停）。
4. B8 每步檢查生成區的 logits 都是有限值。

其他例外也只停掉該 arm、記下 traceback，其餘 arm 照跑。

## 判準（分析腳本 `analyze.py`，機械輸出 `verdict_day1.json`）

### P1 區塊相位弱點（A 對 R，區塊 32）

- 內容區：R 最終輸出中第一個結束 token 之前的位置（LLaDA 結束 token `126081, 126348`；Dream `151643, 151645`）。
- 首個分歧區塊 b*：A 與 R 的內容 token 第一個不同的區塊。**致錯 commit（origin）**：A 在 b* 內最早一個「commit 了與 R 最終 token 不同之內容位置」的步 t*，該步所有不一致的 commit。進入 b* 時兩者上下文完全相同，所以這是 A 在相同狀態下偏離參考的第一個決定。
- **風險集合**：A 在 b* 之前各區塊的全部內容 commit，以及 b* 內 t* 及以前的 commit；從未分歧的題，全部內容 commit 都在風險集合內、沒有事件。
- 相位：`(位置 mod 32) // 8`，四個四分位。各相位的風險 = origin 數 / 風險集合 commit 數（跨題合併）。
- **主統計量**：最高相位風險 / 最低相位風險（兩個相位由點估計決定），以題為單位 bootstrap 2,000 次（seed 20261209）求同一對相位比值的 95% 區間。另報預先指定的尾／首（Q4/Q1）比值。
- **Go（單一模型）**：事件數 ≥30，比值 ≥2.0，且 95% 區間下界 ≥1.3。**Kill**：比值 <1.3。其餘為 inconclusive；事件數 <30 為 inconclusive。
- 次要（只描述，不判生死）：強制 commit（排程 top-1 且信心 <0.9）、「強制或區塊尾」、「強制且區塊尾」在 commit 與 origin 中的占比（卡 2 的「≤20% commit 卻 ≥50% 錯誤」）；同步 commit 寬度（1、2–3、≥4）；token 類別（數字／運算子、連接詞、格式、其他）在 origin 與 commit 中的占比比值（C-S2 的 ≥2 倍）。
- 改善空間（只描述）：A 與 R 的準確率、「R 對 A 錯」與「A 對 R 錯」的題數、兩者平均 NFE。

### P2 批次與精度不變性（A 對 B8、A 對 E）

- 翻轉率：抽出答案字串不同的題數 / 200；另報正誤翻轉率、完整 token 序列不同的比例。
- 準確率差：B8（或 E）減 A，以百分點計。
- 執行間基線：Arep 對 A 的翻轉率。確定性設定下預期為 0；若不為 0，翻轉率的 go 門檻改為扣掉這個基線後計。
- **Go（單一模型）**：B8 或 E 任一者 |準確率差| ≥2 點，或（翻轉率 − 基線）≥5%。**Kill**：B8 與 E 都滿足 |準確率差| <1 點且翻轉率 <2%。其餘 inconclusive；任一 arm 不滿 200 題記為 inconclusive。
- 機制區分（只描述）：B8 的第一次前向，每題比較三種 logits（單獨無補齊、單獨但同樣左補齊加 mask、在批次中）於第 0 區塊的最大絕對差與 argmax 差異數，分出「補齊」與「批次組成（數值非結合性）」兩部分；另報補齊數為 0 與 >0 的題各自的翻轉率；翻轉題的第一個分歧 commit 中 |conf−0.9|<0.01 的比例（卡 C 的不連續放大假說）。

### 整體

任一現象在 LLaDA 與 Dream **兩個**骨幹都是 Go，整體為 **GO**；否則不是。依 COORDINATION 第 3 節，判讀腳本輸出後交獨立審查，再由使用者定案。

## 預算

- 估計（未實測；C4 README 的 3090 實測為 LLaDA 完整解碼 256 步約 37.6 秒）：每個模型 A、E 各約 0.6–0.8 GPU 小時，R 約 2.1 小時，B8 約 0.4 小時，Arep 約 0.15 小時，smoke 約 0.2 小時；兩個模型合計約 8 GPU 小時，上限 10。若實際速度使總量超過 10 GPU 小時，跑完的 arm 照用，未完成的 arm 記為 inconclusive，不改題數。
- 記憶體：BF16 權重約 15–16 GB，batch 8 的 logits 與 softmax 另加約 2–3 GB，估計峰值約 19–20 GB；`min_free_mib` 設 22528。
- 下一步（不在本次）：區塊 64 的週期檢查（需要區塊 64 的參考解碼）、C4 部署設定（window + confirm）的同一分析、MATH-500 與 HumanEval、P3 層敏感度（逐層 3-bit RTN，LLaDA 對 Qwen2.5-7B-Instruct）。

## 凍結紀錄

凍結 commit 記在中樞 `killtests/SUBMITTED.log` 本題的 submit 行與 `RUN.md`（本檔不在凍結後修改）。

## 結果讀取紀錄

（尚無。）
