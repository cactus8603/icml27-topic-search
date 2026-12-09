# 設計卡：推測解碼的 draft 長度預設、調好的靜態值與自適應

撰寫：[claude] 2026-12-09 23:55（台北）

## 問題

推測解碼（draft model 先猜 k 個 token，target 一次驗證）的 k 在 llama.cpp 是固定的命令列預設。issue #34109 回報：Q4_K_M target＋DFlash2 drafter，prose 上 `--spec-draft-n-max 7` 只有 45.1 tok/s，比不開推測（57.7）慢；改 3 得 63.8。EAGLE #209：預設 depth 只得 3.18×，論文 4.4×。maintainer 說自適應方法「很少穩定勝過掃出來的最佳靜態值」。

這張卡要回答：
1. **現象**：在消費級 GPU（RTX 3090）、量化 target、batch 1 的堆疊上，預設 k 相對「每個（模型、格式、任務）調好的最佳靜態 k」損失多少？
2. **訊號**：最佳 k 是否隨設定改變？如果某個單一全域 k 在每個設定都離最佳 5% 以內，那問題只是「預設值選錯」，改一個數字就修好，不值得一篇論文（KILL）。
3. **空間**：現有的自適應規則（llama.cpp 內建的 `p_min` 信心門檻）相對最佳靜態值是贏是輸；以及「逐題選 k」相對「逐設定選 k」還有多少空間（自適應的上界代理）。

## 對照（一天量測）

- 堆疊：llama.cpp（自行以 CUDA 編譯，釘 commit），llama-server，`-np 1`（batch 1），greedy，每題最多 256 token。
- 模型（兩家族 × 兩種 target 格式）：
  - Qwen2.5-7B-Instruct（Q4_K_M、Q8_0）＋Qwen2.5-0.5B-Instruct（Q8_0）draft
  - Llama-3.1-8B-Instruct（Q4_K_M、Q8_0；bartowski 的 GGUF，非 gated）＋Llama-3.2-1B-Instruct（Q8_0）draft
  - Q8_0 是「近乎無損」的對照，用來判斷失效是否只在 4-bit 堆疊出現。
- 任務（三類，各 15 題，固定種子抽樣）：prose（MT-Bench 第一輪，writing/roleplay/humanities/stem）、code（HumanEval）、math（GSM8K test）。
- 條件（14 個）：不開推測；靜態 k=1..10（`p_min=0`）；llama.cpp 內建自適應 `n_max=16` 搭 `p_min ∈ {0.5, 0.75, 0.9}`。
  - **目前預設**＝k=3、`p_min=0`（llama.cpp master 自 2026-05 #23269 起的預設），即條件 `k3`。
  - **舊預設**＝`n_max=16, p_min=0.75`（#23269 之前），即條件 `pmin75_n16`。issue 中的 7 落在靜態掃描內。
- 量測：tok/s（llama.cpp 自報的生成時間）、接受長度（每次 target 前向產出的 token 數）、每個 token 的 target 前向次數、draft 接受率；兩次重複，條件順序每次以種子打亂；每個條件前後記 nvidia-smi（GPU 型號、時脈、使用率、卡上其他人的程序）。

## 預先登記的判定（細節與確切公式見 `code/experiments/spec-draft-length/static-sweep/PREREG.md`）

- **P1 現象**：Q4_K_M target 上，預設（k3）比該格最佳靜態 k 慢 ≥15%，出現在 3 類任務中 ≥2 類，且兩個家族都成立。
- **P2 訊號**：選一個全域 k（使各格最大 regret 最小），仍有 ≥2 格 regret >5%。
- **GO**＝P1 且 P2。**KILL**＝存在單一全域 k，在所有 12 格都在最佳靜態值 5% 以內。其他為 GRAY。
- 次要（只描述，不判生死）：Q8_0 上 P1 是否也成立（量化專屬與否）；`p_min` 自適應相對最佳靜態的 regret；交叉擬合的「逐題選 k」相對「逐格選 k」的增益 H（≥10% 出現在 ≥2 類任務＝自適應有空間）。
- 雜訊防護：一個損失只有在大於該格兩次重複相對差的 2 倍時才計入；全體重複差中位數 >10% 時，計時結論標為不可靠。

## 和卡片的差異

- 卡片用 Qwen3-8B＋DFlash drafter 與 EAGLE-3；本量測改用 llama.cpp 原生的 draft-model 推測（Qwen2.5／Llama-3.x 小模型當 draft），因為官方 GGUF 齊全、在 3090 上穩定，而且不需要額外的 drafter 權重。DFlash／EAGLE-3 留待之後。
- 卡片的「隱馬可夫非預知上界」不在一天量測內；改用交叉擬合的逐題選 k 當上界代理（只捕捉題間異質性，不含題內）。
- HF transformers 第二堆疊與「同記憶體小模型」（K7）這次不做，GPU 預算優先給重複次數。
