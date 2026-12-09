# KV 量化的 Jensen 偏差修正｜設計卡

## 假設

被量化的 key 的 logit 是 ŝ = s + δ，δ = s·qᵀε，s = 1/√d。若把 ε_c 當成 U(±Δ_c/2)，E[e^ŝ] = e^s · e^{b}，b ≈ σ²/2 = s²/24 · Σ_c q_c² Δ_c²（Tuncer 等人 Eq. 13/15）。softmax 對整體平移不變，所以偏差只在「有些 key 被量化、有些沒有」或「各 key 的 Δ 不同」時才改變注意力。KIVI 類方法剛好兩者都有：最近 R 個 token 是 FP 殘差窗口，key 逐 channel 量化時 Δ 隨 token 區塊而變。

1. **現象**：在 INT2 下，量化區的注意力總質量平均上升（Δmass > 0），且各 head 觀察到的 log 分配函數膨脹 log(Z_q/Z_fp) 與預測值 log Σ p_j e^{b_j} 同序。
2. **訊號**：扣掉 b 之後，INT2 補回 INT2→INT4 的一部分差距。
3. **空間**：INT2 與 FP16 之間要有可量的差距，否則沒有東西可補。

## 和前作的差異（delta）

- 原論文以影片擴散為主，key 預設逐 token 量化（group 32），逐 channel 只在附錄 E 用單一共用常數校正。附錄 O 有三個 LLM（Llama-3.1-8B、Mistral-7B-v0.3、Qwen2.5-32B）的 INT2 teacher-forced NLL 小型診斷，作者自稱「不是完整的 LLM 基準」，沒有 INT4 對照、沒有下游任務 [arXiv 2605.26266，HTML 版]。
- 本題的差異：KIVI 式逐 channel key（Δ 逐區塊逐 channel，校正逐區塊而非單一常數）、FP 殘差窗口、INT4 對照、長脈絡檢索與 GSM8K 生成。附帶檢驗均勻雜訊假設（確定性捨入下實測 δ 變異數 ÷ 預測值）與 Taylor／精確 sinh 形式的差距（論文自己說 INT2 會過度校正）。
- 相近的 LLM 工作：KIVI、KVQuant、QJL 只降低量化誤差，沒有期望偏差校正。HeadQ（2605.03562）在校準學到的 query 基底上加低秩 logit 修正（需校準）。KVLinC（2510.05373）用訓練過的線性校正器。2605.08114 指出 QJL 類無偏估計的變異會經 Jensen 放大 softmax 失真。HyperQuant（2606.23406）提到 key 偏差累積在 softmax 分母。以上都不是零參數的期望校正；只依搜尋摘要判斷，未讀全文。

## 怎麼比

模型為 Qwen2.5-7B-Instruct 與 Mistral-7B-Instruct-v0.3，BF16 權重。原計畫的 Llama-3.1-8B-Instruct 是 gated，本機沒有存取權，依任務說明改用兩個非 gated 家族。

| 量化器 | key | value | 位元 | group |
|---|---|---|---|---|
| kivi | 逐 channel，每 G 個 token 一組 | 逐 token，每 G 個 channel 一組 | 4 / 3 / 2 | 32 / 128 |
| tok | 逐 token，每 G 個 channel 一組 | 同左 | 4 / 2 | 32 / 128 |

皆為非對稱 RTN、fp32 尺度與零點（fake-quant）。FP 殘差窗口 R = 128：位置 t 的 query 看到的 key j，只有在 j 所屬的 G-token 區塊完整且結束於 t+1−R 之前時才用量化值，因此殘差窗口介於 R 與 R+G−1 之間。attention sink 不特別保留，和 KIVI 相同。

對照組：fp16；同位元未校正；校正（Taylor，論文 Eq. 13/15）；兩個單一參數的重新校準基線，在 WikiText-2 train 上調好後固定：量化區 logit 減一個常數 β、全部 logit 除以溫度 τ。另有 INT3 與 INT4+校正（只在 perplexity）。

三種量測：

1. **機制**（WikiText-2 validation 6 個 4096-token 視窗，FP 前向，旁算量化版本）：每層每 head 的 Δmass、注意力輸出相對誤差（未校正／校正）、依 FP logit 排名分箱的 Δp、依 FP 注意力熵三分位的 Δmass、log Z 觀察對預測、實測 δ 變異數對均勻模型、Taylor 對精確 sinh。
2. **perplexity**（WikiText-2 test 24 視窗＋C4 validation 24 視窗，每窗 4096 token，模擬逐 token 解碼：每個位置都套用上述量化區規則）。
3. **下游**：多鍵 needle 檢索 100 題（約 16K token，4 根 needle，脈絡 FP prefill 後量化，問題與答案在量化 cache 下處理），GSM8K test 100 題（8-shot CoT，few-shot 前綴 FP prefill 後量化，題目與生成在量化 cache 下）。皆為貪婪解碼、批次 1。

## 預先登記的判定（摘要，正本見 PREREG.md 與 thresholds.json）

主要設定 KIVI INT2 g32（KIVI-2 預設）。三個端點：perplexity（每 token NLL）、needle 準確率、GSM8K 準確率。

- **空間**：INT2 與 fp16 的差距 ≥ 0.02 nats/token 或 ≥ 3 分；且 INT4−INT2 ≥ 0.01 nats 或 ≥ 2 分，該端點才計入。兩個模型都沒有可計入的端點 → KILL（沒有空間）。
- **現象**：kivi-2-g32 下 ≥70% 的（層, head）Δmass > 0，且 log Z 觀察對預測的 Spearman ≥ 0.6。任一模型 <50% → KILL（方向不一致）。
- **訊號**：補回比例 = (校正 − INT2)/(INT4 − INT2)，每個模型取可計入端點的中位數。兩個模型都 ≥ 40% 且現象通過 → GO；兩個模型都 < 15% → KILL；其他 → 灰區，交使用者決定。
- 和調好的 β、τ 的比較，以及 g128、tok、補回 FP 差距比例，只描述，不判生死（COORDINATION 第 3.4 節）。卡片原本的「贏調好溫度 ≥1 分」改列描述項。

## 和 ELSA 的 online-softmax 合併怎麼組合（設計註記）

ELSA 以 (m, ℓ, o) 的 monoid 掃描合併區塊。校正只是把量化 key 的分數從 s_j 換成 s_j − b_j，不改結合律，所以精確性不受影響。

- KIVI 逐 channel key：同一 G-token 區塊內 Δ 相同，b 對一個 query 在整個區塊是常數 b_blk = s²/24 · ⟨q², Δ²_blk⟩。合併時只要把該區塊的 (ℓ, o) 乘上 e^{−b_blk}，等價於 m 加上 b_blk。每個區塊每個 query 多一個長度 d 的內積，不需要第二趟 kernel，也不增加記憶體（Δ² 已在量化中繼資料中）。
- 逐 token key：b 逐 key 不同，要在區塊內算 q²·Δ²_j，每個 key 多 d/G 個乘加（group 已知時可先把 q² 依 group 加總）。仍在同一趟掃描內完成。
- FP 殘差窗口與 sink 不加校正，以 b = 0 的區塊進入同一合併。

## 已知限制

- 確定性 RTN 的誤差並非隨機；均勻雜訊模型是否成立由機制量測的變異數比檢查。
- fake-quant 不量測速度或實際記憶體；以每 token 位元數比較。
- 只用兩個 7B 家族、兩種量化器；dLLM（LLaDA dual-cache）與 Hadamard 旋轉留待通過後再做。
- K7 的「多保留 FP 殘差 token」替代方案未在本次量測。

[目前結果](VERDICT.md) · [執行方式](RUN.md) · [介紹卡](README.md)
