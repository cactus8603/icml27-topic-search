# 報告 66：第三條線（只用本機 3090 的 efficient AI）選題結果

[claude] 2026-12-09 23:50。使用者 2026-12-09 決定：RANA（多條件檢索）接近完成，本機 3090 開第三條線，方向為 efficient AI。完整研究筆記在本機 `/ssd5/cactus8603/ncm/research/`（lit/S1–S18、deep/D1–D4、review/F1–F6、cards/），不進版控；本報告只摘結論。

## 使用者訂的條件（2026-12-09，依對話順序）

- 效率相關；只用本機 3090（24 GB、≤8B、總量約 300 GPU 小時）；ICML 2027（1/22 全文）。
- 現有方法離上限或合法參考點還有可量的空間。
- 不擁擠；後改為「領域可以擁擠，角度要有實質延伸」。使用者原話：「本來就會很多角度被佔走…我們要的是再延伸一點、再做出一點改變和貢獻」。
- 少量訓練可以；偏好「上限加方法」或「有效的轉換」。
- 應用面不能太窄。
- 不做蛋白質、生醫、機器人。
- 實驗室資產：ELSA（2604.23798）與 C4（2607.28166，使用者為二作；也是 ICLR'27 投稿，12/16 公布結果）。可以的話希望有續作。

## 淘汰的方向（摘要）

NCM 層級提早結束（oracle 只省 25–28%，且只有一個模型家族）、NCM 資訊分配假說（被否定）、ELSA 當主題的續作（頁級可靠上界鬆 10–42 nats，需讀 94–100% 的頁）、時間序列耦合抽樣（只剩 Kronos，太窄）、2:4 剪枝最佳性證書（vLLM 已移除 2:4）、LLM 耦合抽樣（QuasiMoTTo 2607.01179 已近上限）、KV 實例下界與 VLM KV 壓縮（下界鬆或延伸太小）、精確 speculative diffusion、dLLM forking、壓縮損失認證 G（2608.15046 與 ICLR'27 34VlQmtqkM 已佔大半）。

## 進入一天量測的三題（使用者 2026-12-09 同意三題同時開始）

| 題目 | 資料夾 | 核心觀察（待我們自己量） | 實驗室資產 |
|---|---|---|---|
| dLLM 相位現象組合包 | [topics/dllm-phase-phenomena](../topics/dllm-phase-phenomena/) | 壓縮敏感層與 AR 相反；區塊內提交相位弱點；結果隨 batch／精度改變 | C4 平台與軌跡 |
| KV 量化的 Jensen 偏差修正 | [topics/kvquant-jensen-bias](../topics/kvquant-jensen-bias/) | 量化後的 key 系統性多拿注意力；校正後 INT2 追近 INT4 | ELSA 合併步驟可吸收偏差項 |
| 推測解碼 draft 長度 | [topics/spec-draft-length](../topics/spec-draft-length/) | 量化消費級環境上預設 draft 長度比不開推測還慢 | — |

另：C（固定碼率 WaterSIC）只做先例查核，結果在本機 `deep/D4_C_watersic_prior_art.md`。

## 時程與判準

- 每題 ≤10 GPU 小時、門檻寫在各題 PREREG，先 commit 再送 GPU（協作規則第 2 節）。
- 12/12 依量測結果決定：通過者做深入研究；全部未通過則放棄第三條線。
- 12/16 ICLR 公布 C4 結果後，再定 dLLM 題目的定位（若 C4 改投 ICML，兩篇貢獻需切開）。
