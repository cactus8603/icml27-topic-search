# 預先登記｜kvquant-jensen-bias 一天量測（day1）

[claude] 2026-12-10 凍結。凍結版本就是第一個包含本檔的 commit（`icml27-topic-search@<sha>`，記在 `killtests/SUBMITTED.log` 的送件行）；執行一律從該 commit 的 `git archive` 副本進行。

## 問題

KIVI 類 KV 量化（逐 channel key、FP 殘差窗口）在 LLM 上是否有 Jensen 偏差（量化 key 平均多拿注意力），零參數校正 b = s²/24 · Σ_c q_c² Δ_c²（Tuncer 等人，arXiv 2605.26266，Eq. 13/15）能補回多少 INT2→INT4 的差距。

## 模型（BF16 權重，HF transformers 4.51.3，torch 2.5.1）

- `Qwen/Qwen2.5-7B-Instruct@a09a35458c702b33eeacc393d103063234e8bc28`
- `mistralai/Mistral-7B-Instruct-v0.3@c170c708c41dac9275d15a8fff4eca08d52bab71`

卡片原列的 Llama-3.1-8B-Instruct 是 gated，本機沒有 token，改用以上兩個非 gated 家族。

## 量化條件（`kvsim.py`）

- 非對稱 RTN，fp32 尺度與零點；fake-quant，反量化後以 BF16 存放。
- `kivi-<b>-g<G>`：key 逐 channel，每 G 個 token 一組；value 逐 token，每 G 個 channel 一組。
- `tok-<b>-g<G>`：key 與 value 都逐 token，每 G 個 channel 一組。
- FP 殘差：R = 128。query 位置 t 時，key j 用量化值若且唯若 j < n_q(t) = ⌊max(t+1−R, 0)/G⌋·G。
- `+corr`：量化 key 的 logit 減 b_tj = s²/24 · Σ_c q_tc² Δ_jc²（s = 1/√d；Taylor 二階）。
- `+offset`：量化 key 的 logit 減常數 β；`+temp`：全部 logit 除以 τ。β ∈ {0.1, 0.25, 0.5, 1, 2}、τ ∈ {0.9, 0.95, 1.0, 1.05, 1.1}，以 `kivi-2-g32` 在 WikiText-2 train 6 個 4096-token 視窗的合併 NLL 取最小者，之後固定（`dev_tune.json`）。

## 資料與題目選取（seed 20261209，`config.json`）

| 用途 | 資料（固定版本） | 選取 |
|---|---|---|
| 調 β、τ | WikiText-2 raw train（`Salesforce/wikitext@b08601e0`） | 4096-token 不重疊視窗中依 seed+1 洗牌取 6 個 |
| 機制量測 | WikiText-2 raw validation | 依 seed+2 取 6 個 4096-token 視窗；每窗每層取最後 256 個 query |
| perplexity | WikiText-2 raw test；C4 `en/c4-validation.00000-of-00008.json.gz`（`allenai/c4@1588ec45`） | 各 24 個 4096-token 視窗（seed+3／seed+4；C4 文件依 seed 洗牌後串接） |
| 長脈絡檢索 | 合成多鍵 needle：WikiText-2 train 文字當 haystack | 100 題，約 16,000 token，4 根 needle（1 目標 3 干擾），seed+5 |
| GSM8K | `openai/gsm8k@740312ad` main | test 依 seed+7 取 100 題；8-shot 範例取 train（seed+6） |

視窗含 BOS（若模型有）且長度恰為 4096。needle 題以 chat template 包裝，脈絡以 FP prefill，問題與回答在量化 cache 下處理，最多生成 16 token，答案的 7 位數出現在輸出中即算對。GSM8K 用純文字 few-shot（`Question: … Answer: … #### N`），前綴 FP prefill，題目與生成在量化 cache 下，最多 256 token，遇到下一個 `Question:` 停；取 `####` 後的數字，否則取最後一個數字。全部貪婪解碼、批次 1。

## 條件清單

- perplexity：fp；kivi-4/3/2-g32；kivi-4-g32+corr；kivi-2-g32+{corr, offset, temp}；kivi-4/2-g128；kivi-2-g128+corr；tok-4/2-g32；tok-2-g32+corr；tok-4/2-g128；tok-2-g128+corr。
- needle：fp；kivi-4-g32；kivi-2-g32+{無, corr, offset, temp}；kivi-4/2-g128；kivi-2-g128+corr；tok-4-g32；tok-2-g32+{無, corr}。
- GSM8K：fp；kivi-4-g32；kivi-2-g32+{無, corr, offset, temp}；tok-4-g32；tok-2-g32+{無, corr}。
- 機制量測：kivi-2-g32、kivi-2-g128、tok-2-g32、kivi-4-g32。

## 指標與判定（`thresholds.json`，判讀腳本 `analyze.py`）

主要三元組：INT2 = `kivi-2-g32`、INT4 = `kivi-4-g32`、校正 = `kivi-2-g32+corr`。端點：perplexity（M = −每 token NLL，WikiText-2 與 C4 共 48 視窗合併）、needle 準確率、GSM8K 準確率（百分點）。

- **空間**：端點可計入，需 M_fp − M_INT2 ≥ 0.02 nats（perplexity）或 ≥ 3 分（準確率），且 M_INT4 − M_INT2 ≥ 0.01 nats 或 ≥ 2 分。
- **補回比例**：closure = (M_校正 − M_INT2)/(M_INT4 − M_INT2)。每個模型的訊號 = 可計入端點 closure 的中位數。附 2,000 次成對 bootstrap 95% 區間（只描述）。
- **現象**：機制量測中 kivi-2-g32 的每個（層, head），取 6 視窗平均。(a) Δmass = 量化區注意力質量（量化 key）− 同區 FP 質量，取 query 平均；(b) log Z 觀察 = log Σ_{j∈Q} e^{ŝ_j} − log Σ_{j∈Q} e^{s_j}，預測 = log Σ_{j∈Q} softmax_Q(s)_j e^{b_j}。通過：Δmass > 0 的（層, head）比例 ≥ 0.70，且觀察與預測的 Spearman ≥ 0.60。
- **判定（依序）**
  1. 兩個模型都沒有可計入端點 → **KILL（沒有空間）**。
  2. 任一模型 Δmass > 0 的比例 < 0.50 → **KILL（方向不一致）**。
  3. 兩個模型的訊號都 < 0.15（沒有空間的模型視為不足） → **KILL**。
  4. 兩個模型現象都通過且訊號都 ≥ 0.40 → **GO**。
  5. 其他 → **灰區**，交使用者決定。
- **只描述、不判生死**：校正對調好的 β、τ（卡片原本的「贏溫度 ≥1 分」）、對 fp 差距的補回比例、g128 與 tok 的三元組、INT4+校正是否有害、INT3、Δp 依 FP logit 排名分箱、Δmass 依注意力熵三分位、實測 δ 變異數對均勻模型、Taylor 對精確 sinh、needle 深度。

## 執行時的自動檢查（只看正確性）

每個模型先跑 `--smoke`（小輸入，輸出在 `smoke-day1/`）：FP 經模擬路徑與 SDPA 路徑的 NLL 差 < 0.01，且 prefill 後在模擬路徑續算的 logit 與一次性計算的最大差 < 5%·logit 尺度；不通過即以 exit code 3 停止，不放寬門檻。

## 與卡片的差異

- 模型改為 Qwen2.5-7B-Instruct 與 Mistral-7B-Instruct-v0.3（Llama gated）。
- LongBench 4 子任務改為合成多鍵 needle 100 題（不需額外下載、可控深度）；RULER NIAH-MK 也是合成。
- 卡片 Go 的「≥30% FP 差距」改為任務指定的「≥40% INT2→INT4 差距」，FP 差距比例列描述；「贏調好溫度 ≥1 分」依 COORDINATION 第 3.4 節改為描述。
- 卡片的 Hadamard 旋轉＋逐 token 組沒有做，改做不旋轉的逐 token RTN（論文的預設量化器形式）。

## 修改紀錄

- [claude] 2026-12-10 00:10：初版凍結。凍結前只在 CPU 上用隨機初始化的 2 層小模型跑過 smoke（`smoke-tinycpu/`，檢查流程，數值無意義）；沒有讀過任何真實模型的結果。
