# 推測解碼的 draft 長度

**一天量測中**（2026-12-09 起）

## 介紹卡

推測解碼每輪讓小模型先猜 k 個 token，再由大模型一次驗證。llama.cpp 的使用者回報：在 4-bit 量化的消費級 GPU 上，預設的 k 會讓推測解碼比不開還慢，而調好的固定 k 能快約一成。本題量出「預設 k」「每個設定調好的最佳固定 k」「現有自適應方法」三者在多個模型與任務上的差距，判斷自適應方法還有多少空間。

來源觀察：llama.cpp issue #34109、EAGLE issue #209（見研究筆記 `/ssd5/cactus8603/ncm/research/cards/DE_issues_defaults.md` 卡 A）；中樞報告 66。

- [設計卡](DESIGN.md)　假設、對照與判定門檻
- [資料集、環境與執行方式](RUN.md)
- [程式與設定](code/)（一天量測：`code/experiments/spec-draft-length/static-sweep/`，含 PREREG.md）
- [目前結果](VERDICT.md)
