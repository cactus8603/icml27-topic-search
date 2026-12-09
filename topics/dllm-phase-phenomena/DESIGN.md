# dLLM 相位現象組合包｜設計卡

**假設**

1. **P1 區塊相位弱點**：在半自迴歸區塊解碼的門檻式加速下，偏離完整解碼的第一個 commit 會集中在區塊內某些相位（例如區塊尾端，沒有右側上下文），平均準確率會把它蓋掉。來源：F6 種子 S1、iclr27 鏡像卡 2（end-anchoring、聯合風險、強制 commit）、C-S2（token 類別）。
2. **P2 批次與精度不變性**：門檻 commit 是 logit 的不連續函數，所以 batch 組成、補齊或注意力精度的微小數值差，會被放大成不同的 commit 集合與答案。來源：Fast-dLLM issue #39（batch 64 對 4 差 5.7 分）、DE 卡 C。要分清楚是補齊／遮罩的實作問題，還是數值非結合性。
3. **P3 層敏感度**（下一步）：dLLM 壓縮時敏感的層與自迴歸模型相反。來源：iclr27 鏡像卡 3。

**怎麼比**

- 平台是 C4（實驗室程式，固定 commit），兩個骨幹 LLaDA-8B-Instruct 與 Dream-7B-Instruct，GSM8K test 固定 200 題。
- P1：門檻取樣器（τ=0.9，區塊 32）對同區塊的完整解碼。進入首個分歧區塊時兩者上下文相同，把門檻取樣器在該區塊第一個與完整解碼不同的 commit 當作致錯 commit，算各相位的風險（致錯數 / 風險集合 commit 數）。
- P2：同一取樣器 batch 1 對 batch 8（左補齊），bf16 注意力對 fp32 注意力，全部在確定性設定下；另重跑 batch 1 當執行間基線，並在第一次前向分解補齊與批次組成兩部分的 logit 差。

**判定門檻**（詳見 [PREREG](code/experiments/dllm-phase-phenomena/day1/PREREG.md)）

- P1 Go：最差相位 / 最佳相位的風險比 ≥2.0，bootstrap 95% 區間下界 ≥1.3，事件 ≥30；Kill：比值 <1.3。
- P2 Go：batch 或精度任一對照的準確率差 ≥2 點，或答案翻轉率（扣執行間基線）≥5%；Kill：兩個對照都是差 <1 點且翻轉 <2%。
- 整體 GO：至少一個現象在兩個骨幹上都 Go。

**下一步（不在本次預算）**

區塊 64 的週期檢查、C4 部署設定（window + confirm）的同一分析、MATH-500 與 HumanEval 子集、P3 逐層 3-bit RTN 對 Qwen2.5-7B-Instruct。

[執行方式](RUN.md) · [介紹卡](README.md)
