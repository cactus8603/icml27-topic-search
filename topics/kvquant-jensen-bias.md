# KV 量化的 Jensen 偏差修正

**一天量測中**（2026-12-09 起）

KV cache 量化後，softmax 是凸函數，量化誤差會讓部分 key 系統性地多拿注意力。影片擴散模型上已有人校正這個偏差，讓 INT2 追近 INT4。本題檢查同樣的偏差在 LLM 是否存在、是否夠大，以及一個不需參數的校正能否在多種 KV 量化器上通用。校正項可併進 ELSA 的 online-softmax 合併步驟。

[資料夾](kvquant-jensen-bias/) · [報告 66](../reports/2026-12-09-66-efficient-ai-third-line.md)
