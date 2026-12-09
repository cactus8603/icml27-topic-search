# KV 量化的 Jensen 偏差修正

**一天量測中**（2026-12-09 起）

## 介紹卡

KV cache 量化後，softmax 的指數是凸函數，量化誤差會讓被量化的 key 平均多拿注意力，把質量從全精度的近期 token 搶走。Tuncer 等人（arXiv 2605.26266，ICML'26；ICLR'27 投稿 BDngj01uEj）在影片擴散上推出一個不需參數的逐分數校正：從量化步長和 query 算出 b = s²/24 · Σ_c q_c² Δ_c²，從被量化 key 的 logit 扣掉。INT2 加校正可接近 BF16，並追平或超過 INT4。

本題檢查三件事：同樣的偏差在 LLM 的 KIVI 類設定（逐 channel key、FP 殘差窗口）是否存在、方向是否一致；校正能補回多少 INT2→INT4 的差距；這個差距本身是否大到值得做。校正可以併進 ELSA 的 online-softmax 合併步驟。

- [設計卡](DESIGN.md)　假設、對照與判定門檻
- [資料集、環境與執行方式](RUN.md)
- [程式與預登記](code/experiments/kvquant-jensen-bias/day1/)（[PREREG](code/experiments/kvquant-jensen-bias/day1/PREREG.md)）；補充條件 [sink 保 FP](code/experiments/kvquant-jensen-bias/day1/PREREG_ADDENDUM_sinkfp.md)（次要，事前登記）
- [目前結果](VERDICT.md)
- [報告 66](../../reports/2026-12-09-66-efficient-ai-third-line.md) · [來源卡](../kvquant-jensen-bias.md)
