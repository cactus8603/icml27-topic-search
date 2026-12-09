# 預先登記補充｜sink 保 FP 條件（SUPPLEMENTARY，次要）

[claude] 2026-12-10 02:01 撰寫，**在任何結果出現之前**。凍結版本就是第一個包含本檔的 commit（記在 `killtests/SUBMITTED.log` 的送件行）。

## 撰寫時的狀態（證明尚未看到結果）

- 主工作 `local3090-3557897`（`icml27-topic-search@1bf653b`）的佇列狀態檔 `/ssd4/cactus8603/icml/dl/kvquant-jensen-bias/day1/queue-qwen.json`：`"status": "waiting"`、`"selected_gpu": null`、`"updated_at": "2026-12-10T02:01:05+08:00"`。主工作還沒拿到 GPU，`day1/` 底下只有佇列檔與其 lock，沒有任何量測輸出。
- 撰寫者只看了佇列狀態檔，沒有打開 `/ssd4/cactus8603/icml/dl/kvquant-jensen-bias/` 底下任何結果檔。CPU 上用隨機初始化 2 層小模型的 plumbing smoke（`smoke-tinycpu_sinkfp/`）只檢查能跑完，數值無意義、未讀。

## 主判定不變

[PREREG.md](PREREG.md) 與 `thresholds.json`（`@1bf653b`）的主設定、門檻與判定**一字不改**。一天量測的正式判定仍然只由主設定 `kivi-2-g32`／`kivi-4-g32`／`kivi-2-g32+corr` 決定。本補充是**次要**條件：它的判定與主判定並列報告，**永遠不取代、不推翻、不改寫主判定**；主判定是 KILL 時，本補充通過也不會讓它變成 GO。補充的結果只用來決定後續方向（見最後一節）。

## 為什麼加這個條件

獨立的理論分析與 Qwen2.5-3B 真實 key 的 CPU 檢查（`/ssd5/cactus8603/ncm/research/deep/D6_kvquant_jensen_bias.md`，腳本在 `D6_checks/`；只用 3B、單層、FP 輸入，與本題的 7B 量測無關）指出：

1. 主設定不保留 attention sink。sink 落在量化區時，量化區內 p > ½ 的主導 key 有 99% 以上是 sink，二階展開顯示這時原論文的校正會過度校正（把 sink 的質量再扣掉），補回比例可能為負，log Z 的 Spearman 也可能低於 0.6。
2. 第一個 G-token 區塊（G = 量化 group 大小，含 sink）保持 FP 時，3B 上的預測與觀察一致。
3. 二階展開給出自洽校正 c_j = b_j(1 − 2p̂_j)，在主導 key 上不再過度校正。

這是事前的預測，不是結果。sink 保 FP 本身是 KVQuant 已有的做法；本補充只測「保 FP 之後，校正是否照理論運作」。

## 條件（程式在 [`../day1_sinkfp/`](../day1_sinkfp/)）

`day1_sinkfp/` 是凍結的 `day1/` 程式的複本，加上兩個旗標，預設關閉；`day1/` 的凍結檔一個字都沒改。

- **`-sinkfp`**（`QCfg.sink = G`）：位置 j < G 的 key 與 value 永遠用 bf16 原值、不加任何校正。量化規則從 PREREG 的 j < n_q(t) 改為 G ≤ j < n_q(t)；其餘（R = 128、區塊對齊、量化器、RTN、fp32 尺度）完全相同。
- **`+selfc`**：自洽校正。先照 PREREG 的 Taylor 校正 b_tj = s²/24·Σ_c q_tc²Δ_jc² 算整列 softmax 得到 p̂_tj，再把量化 key 的 logit 從 ŝ_tj − b_tj 改成 ŝ_tj − b_tj(1 − 2p̂_tj)。仍然零參數、零校準。
- 預設路徑等價：`test_kvsim.py` 的 `test_default_off_identical_to_frozen` 檢查所有凍結的條件名在新舊兩個模組下輸出逐位元相同（`torch.equal`），機制量測的紀錄也完全相同。

## 模型、資料、指標、門檻：與主 PREREG 相同

模型、固定版本、資料、題目選取、seed、視窗、解碼方式、smoke 自動檢查、端點定義、bootstrap，全部照 [PREREG.md](PREREG.md)。數值門檻與 `day1/thresholds.json` 相同（`day1_sinkfp/thresholds.json` 只換條件名，數值逐項比對相同）。

### 條件清單

- perplexity：fp；kivi-4-g32-sinkfp；kivi-2-g32-sinkfp+{無, corr, selfc}；kivi-2-g32+selfc；tok-4-g32-sinkfp；tok-2-g32-sinkfp+{無, corr}。
- needle、GSM8K：fp；kivi-4-g32-sinkfp；kivi-2-g32-sinkfp+{無, corr, selfc}；kivi-2-g32+selfc。
- 機制量測：kivi-2-g32-sinkfp、kivi-4-g32-sinkfp、tok-2-g32-sinkfp。量化區 Q 定義為 G ≤ j < n_q(t)（sink 區塊不算在 Q 內）。
- 不跑 dev_tune；β、τ 基線不在本補充內。g128 不在本補充內。

### 補充的判定（與主 PREREG 同一套規則，只換三元組）

主三元組換成 INT2 = `kivi-2-g32-sinkfp`、INT4 = `kivi-4-g32-sinkfp`、校正 = `kivi-2-g32-sinkfp+corr`；現象用 `kivi-2-g32-sinkfp`。空間（≥ 0.02 nats 或 ≥ 3 分，且 INT4−INT2 ≥ 0.01 nats 或 ≥ 2 分）、現象（Δmass > 0 的比例 ≥ 0.70 且 log Z Spearman ≥ 0.60；< 0.50 為方向不一致）、訊號（兩個模型都 ≥ 0.40 → GO；都 < 0.15 → KILL；其他灰區）與判定順序 1–5 都照主 PREREG。由 `day1_sinkfp/analyze.py` 機械輸出，標記為「supplementary sink-FP verdict」。

只描述、不判生死：`kivi-2-g32-sinkfp+selfc` 的補回比例（相對同一組 INT2／INT4）、selfc 對 corr 的差、`kivi-2-g32+selfc`（sink 被量化時的自洽校正）、tok 三元組、對 fp 差距的補回比例，以及與主設定同名指標的並列比較。

## 怎麼報告

1. 主判定（`day1/aggregate.json`）先報，原樣不動。
2. 補充判定緊接在後，標題寫「補充（sink 保 FP，事前登記，次要）」，附本檔連結與凍結 commit。
3. 兩者並列成一張表：主設定與 sink-FP 設定各自的空間、現象、訊號與判定。不挑較好的那一個當結論。
4. 讀法（事前約定，只決定下一步，不改主判定）：
   - 主 KILL、補充也 KILL（兩個模型補回 < 15%）→ 停。
   - 主 KILL 或灰區、補充 GO → 主判定照實記為 KILL／灰區；交使用者決定是否以 sink 保 FP 為新的主設定，另開新的 PREREG，並把主設定的失敗寫進論文。
   - 主 GO → 補充只作為消融描述。
5. 和主判定一樣，程式審查通過之前不跑 `analyze.py`、不讀結果。

## 執行

與主工作分開送件：`day1_sinkfp/launch.py --tag day1_sinkfp --with-smoke`，min_free 與主工作相同（23552 MiB），經同一個共用鎖佇列，一次只佔一張卡。輸出在 `/ssd4/cactus8603/icml/dl/kvquant-jensen-bias/day1_sinkfp/<模型>/`，smoke 在 `smoke-day1_sinkfp/`。條件數少於主工作（perplexity 9 對 17、needle 6 對 12、GSM8K 6 對 9、不跑 dev_tune），預算不超過主工作。

## 修改紀錄

- [claude] 2026-12-10 02:01：初版，主工作仍在排隊、無任何結果時撰寫。
