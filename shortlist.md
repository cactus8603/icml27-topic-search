# 研究題目排程

[題目狀態、介紹與設計](README.md) · [共同判準](criteria.md) · [作業紀錄](killtests/SUBMITTED.log)

## 主攻（2026-11-17）

1. [多條件檢索](topics/compositional-retrieval/)　第一主攻，本機 3090。
2. [多保真度資料歸因](topics/multifidelity-attribution/)　**H200 主線（2026-11-17 升級）**：期望真值停損現象與空間 PASS、訊號 GREY。本題 H200 作業優先於所有其他題目；下一步是同成本便宜基線停損。

## 第三條線：本機 3090 efficient AI（2026-12-09 使用者決定）

RANA 接近完成，本機 3090 開第三條線。三題同時做一天量測，12/12 決定（[報告 66](reports/2026-12-09-66-efficient-ai-third-line.md)）：

1. [dLLM 相位現象組合包](topics/dllm-phase-phenomena.md)（C4 續作候選）
2. [KV 量化的 Jensen 偏差修正](topics/kvquant-jensen-bias.md)
3. [推測解碼的 draft 長度](topics/spec-draft-length.md)　**最低優先（2026-12-10 使用者決定）**：一天量測 GRAY（暫定，共用卡計時噪音 22.5%），低負載重跑等其他題目判定後再決定。

固定碼率 WaterSIC 只做先例查核。

## 已通過入池判準

- [多條件檢索](topics/compositional-retrieval/)的同圖三句排序通過。跨圖的新召回方法由各自的實驗設計驗證。

## 暫緩（2026-11-17 使用者決定）

1. [用訓練前的 Λ 預測防禦漏出](topics/inoculation-lambda/)　只跑完西語臂間停損，之後暫緩。
2. [文生圖罕見失敗的機率估計](topics/t2i-rare-failure/)　佇列中的作業跑完後不再送件。
3. [強驗證器與少量金標](topics/fallible-verifier/)　閒置。

## 暫停

- [RL 稀疏決策蒸餾](topics/rl-sparse-distill/)　2026-11-17 使用者決定暫停：完整論文約需 500–800 H200 GPU 小時，時間不夠（[報告 63](reports/2026-11-16-63-full-paper-resources-and-allocation.md)）。

後續探針與判讀更新在各題資料夾。GPU 作業依協作規則與當前佇列安排。
