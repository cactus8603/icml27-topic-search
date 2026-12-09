# Independent review: spec-draft-length day 1 (static-sweep-v1)

Reviewer: [claude] independent reviewer subagent, 2026-12-10 (Taipei)
Scope: code vs PREREG fidelity, code identity with the frozen commit, run completeness, timing validity, and analysis correctness.
Blinding: I did **not** run `analyze.py` and did not compute regrets, best k, speedups, or P1/P2/KILL. Everything I computed from `events.jsonl` is an integrity count: completeness, duplicates, stop types, output equality with `none`, contamination flags, and the spread between the two repeats. The last two are the PREREG's own reliability flags.

Frozen commit `ed89ed7`. Launch logged at `4b0b677` (`killtests/SUBMITTED.log`, job local3090-1721162). Output: `/ssd4/cactus8603/icml/dl/spec-draft-length/runs/static-sweep-v1/`.

## Verdict: PASS-WITH-CAVEATS

The run is complete, and the code that ran is byte-identical to the frozen commit. `analyze.py` follows the PREREG formulas faithfully, and I found no bug that would invalidate the verdict. However, the PREREG's own reliability rules will mark the timing verdict **provisional**: more than half of the runs are contaminated, and the median spread between repeats is well above 10%. The noise guard is very strict at this spread. Treat any speed verdict as provisional, as PREREG §6 says, and confirm it with a low-load rerun. The results may be read on that basis.

## 1. Fidelity to PREREG

| Item | PREREG | Code / run | OK |
|---|---|---|---|
| llama.cpp | 279ba5e | `third_party/llama.cpp` HEAD = 279ba5e, clean; libs built 23:39–23:45, before launch | yes |
| Default k | n_max=3, n_min=0, p_min=0 | `common/common.h:351-355` at 279ba5e confirms the default | yes |
| Server flags | `--spec-type draft-simple -ngl 99 -fa on -c 4096 -np 1 -t 8 --seed 0 -ngld 99` | `server_cmd()`; the echoed `cmd` of all 112 runs matches the condition's n_max/p_min; `none` has no `-md` | yes |
| Models / quant | 4 settings, Q4_K_M / Q8_0 targets, Q8_0 drafts, pinned revisions | config paths are pinned snapshot dirs that match PREREG §2 | yes |
| Request | apply-template → /completion, n_predict 256, temp 0, top_k 1, seed 0, cache_prompt false | `complete()`; `prompt_n` is identical across all conditions/reps for each prompt (0/180 vary), so the prompt cache was not reused | yes |
| Prompts | 45 (15/task), sha256 d4a2a4bb…0269 | file sha matches; 15/15/15; 45 unique ids | yes |
| Conditions | none, k1..k10, pmin{50,75,90}_n16 | config | yes |
| Repeats / order | 2; shuffled with `Random(f"20261209-{setting}-{rep}")`; settings qwen_q4km, llama_q4km, qwen_q8, llama_q8 | the actual order of the 112 `cond_done` rows equals the PREREG order exactly | yes |
| Warm-up | one discarded 32-token request per server | yes | yes |
| Speed | Σn/Σms per (setting, task, rep), then mean over reps | `agg()` / `analyze()` | yes |
| Acceptance length / passes per token | Σn / Σ(n−acc) and its inverse | `agg()` | yes (see m3) |
| regret | 1 − speed(c)/max over static k1..k10 | baseline = best over `static_conditions` only (k3 included, so regret(k3) ≥ 0); positive = slower; per cell (setting, task), no mixing of cells | yes |
| spread | (max−min)/mean over 2 reps | yes; the median is taken over all (cell, condition) pairs, n=168 | yes |
| Counting rule | reg ≥ th and reg > 2·max(spread(c), spread(best)) | `counts()` | yes |
| P1 | Q4_K_M only; k3 counted at 15% in ≥2 of 3 tasks, in ≥2 families | `fam_tasks` per family, `len(set(tasks)) >= 2`, families ≥ 2 | yes |
| P2 | k* = argmin_k max over 12 cells of regret; ≥2 cells counted at 5% | gk is over all 12 cells (Q4 and Q8); `miss` uses `counts(…, 0.05)` | yes |
| KILL | max regret(k*) < 5%, point estimate | `gk[kstar] < 0.05` | yes |
| GO | P1 ∧ P2 ∧ ¬KILL, else GRAY | the KILL check runs first, then P1 ∧ P2 | yes |
| Contamination | median of 3 idle util samples > 20% before or after | `contaminated()`; snapshots are taken before Popen and after stop() | yes |
| Provisional | contaminated > half, or median spread > 10% | yes | yes |

I found no off-by-one error, no wrong baseline, no mixing of cells, and no reversed sign.

## 2. Code identity

- `queue_state.json` shows the job ran `run_sweep.py` and `config.json` from `scratchpad/hub_spec/...`. That clone is at HEAD `4b0b677` with a clean working tree, and nothing differs from `ed89ed7` under `topics/spec-draft-length`.
- The sha256 of every file there (`run_sweep.py` b7adcf13…, `analyze.py` 4f2e8175…, `config.json` 79cdcfbe…, `launch.py`, `prepare_prompts.py`, `PREREG.md`) equals the corresponding file in a fresh clone at ed89ed7. All mtimes are ≤ 23:54:19, before the 23:55:06 start.
- `launch.py` imports `resources.py` from the compositional-retrieval repo. Its mtime is 2026-11-17 and it has no local modifications.
- The `job_start` row echoes argv, settings, conditions, repeats=2 and n_prompts=45.

## 3. Completeness and output equivalence

- The events file has 1 `job_start`, 1 `job_end`, 112 `cond_done`, 0 `cond_failed`, 0 `budget_stop`. There are 5040 `req` rows, all unique (setting, rep, cond, id) keys, exactly 45 per run, and no duplicated runs (no retries or resumes). Queue rc = 0. Run time: 23:55:07 to 04:09:20.
- No timing fields are missing, zero or NaN, and no text is empty. `predicted_n` ≤ 256 everywhere. Stop types: 2712 `limit` (the pre-registered 256-token cap) and 2328 `eos`.
- Every speculative request has draft_n > 0, so speculation was active. Every `none` request has draft_n = 0. accepted ≤ draft_n and accepted ≤ n−1 everywhere.
- Server logs show no errors or OOM. Two runs (`qwen_q4km.r0.k10`, `qwen_q4km.r1.none`) log `common_fit_params: failed to fit params to free device memory … abort`. This is only a warning (auto-fit skipped because `-ngl` was given), and both runs completed with GPU-like throughput. It does show that other tenants held a lot of memory at those times.
- **Losslessness:** greedy speculative output is **not** byte-identical to `none` in about half the items (per setting: 592, 566, 578 and 656 of 1170 identical). The match rate is much higher for k1 than for k≥2, and it is lowest for prose. Outputs are fully deterministic: all 2520 (setting, cond, id) pairs are identical across the two reps. Sampled divergences are fluent near-tie token flips that occur mid-text (median at 38% of the text), not garbage. This is consistent with llama.cpp's batch-shape-dependent kernels (verify batch of k+1 versus single-token decode), not with a correctness bug. `analyze.py` reports this but does not use it as a gate, as pre-registered.

## 4. Timing validity (shared 3090)

- GPU5 (UUID GPU-e76585a5…), an RTX 3090 throughout. The queue admitted the job at 13% util with 21 GB free.
- Other tenants: every request logged 1–2 other compute processes on the card (7 distinct pids, one present for the whole run). By the PREREG contamination rule, **73/112 runs are contaminated**, which is more than half.
- **Median spread between repeats is about 0.22** (p90 about 0.62), against the PREREG's 10% threshold. Throttle reasons in the snapshots include 0x4 (SW power cap) in most samples and 0x24 (with SW thermal slowdown) in 18.
- Therefore `analyze.py` will set `provisional = True` and `timing_unreliable = True`. The PREREG already says how this is handled (§6): the verdict is provisional, GO needs a low-load rerun, and acceptance and passes per token are reported as usual.
- Warm-up: one 32-token request per server; 2 repeats. wall/(prompt+gen ms) has a median of 1.015, so there is no hidden overhead.

## 5. Issues

### BLOCKER
None.

### MAJOR
- **M1. Timing is provisional by the PREREG's own rule.** Contamination is 73/112 and the median spread is about 22%, so the timing-based verdict (P1/P2/KILL) must be reported as provisional and needs a low-load rerun. With a spread this large, the 2×spread noise guard will reject most counted regrets. The mechanical P1/P2 therefore leans structurally toward GRAY, and a GRAY here says little about the phenomenon. Do not read it as evidence against.
- **M2. Utilization is not sampled while requests run.** The contamination flag uses only idle snapshots taken with our server down. During requests, only the other tenants' process list is logged, not their compute. Interference during measurement is therefore unobserved. Any rerun should sample `nvidia-smi` utilization and SM clock while requests are running.
- **M3. The fallback to hardware-independent metrics is underspecified.** PREREG §6 says to switch to acceptance length if timing is unreliable. But acceptance length alone cannot rank k, because draft cost grows with k, and no cost model was pre-registered. Any acceptance-based ranking of k would be post hoc and must be labeled that way.
- **M4. Not lossless (about 50% of items diverge from `none`).** Conditions therefore generate different continuations, and different EOS lengths, for the same prompt. The PREREG expected only "a small amount" of divergence. Speeds are still pooled over tokens, but per-cell comparisons are on different text, and this adds variance. This must be reported. It is not a correctness bug (the divergences are deterministic and fluent).
- **M5. Winner's-curse bias.** "Best static" is the maximum of 10 noisy means. At this noise level, that inflates every regret. P1/P2 are partly protected by the noise guard. KILL uses the point estimate, so it is biased *against* KILL. A clearly labeled post-hoc sensitivity would help: choose k on one repeat and evaluate it on the other.

### MINOR
- m1. Neither the git sha nor the code hashes are written into the run directory. Identity was established above from the queue command path, the clean clone and file hashes. Future runs should record `git rev-parse HEAD` and sha256 values in `job_start`.
- m2. `run_sweep.py` does not check `prompts_sha256` at runtime. The file matches now.
- m3. Passes per token = (n−acc)/n counts the first token, which is produced by the prompt pass, as one target pass. It also counts truncated final steps. This bias is at most about 1 pass per request, applies equally to all conditions, and does not matter here.
- m4. Latent: if a condition fails partway and is resumed, `load()` would keep both attempts' `req` rows (it filters only on the `cond_done` key). Also, `cond_failed` does not make the exit code non-zero. Neither was triggered: there were 0 failures and 0 duplicates.
- m5. The threshold comparisons are "≥ th" (PREREG §6), while some prose says "> 5%". The code follows the PREREG's formal rule.
- m6. "≥15% slower" is defined as speed(k3) ≤ 0.85 × best (PREREG §5), not as best/default ≥ 1.15. This is consistent with the PREREG; state it explicitly in the write-up.
- m7. At these settings, 54% of generations stop at the 256-token cap. This is by design, but the throughput reflects a 256-token horizon.

## Recommendation
Proceed to run `analyze.py` and read the results with these caveats:
- Report the verdict with the `provisional` and `timing_unreliable` flags it will carry.
- Report M4 (losslessness) next to the speed numbers.
- Do not treat a timing-based GO or KILL as final until the low-load rerun (PREREG §6) is done, with utilization sampled during requests (M2).
