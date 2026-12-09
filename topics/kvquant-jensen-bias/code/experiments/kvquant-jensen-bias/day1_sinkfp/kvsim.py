"""[claude] Simulated (fake-quant) KV-cache quantization with the Jensen-bias logit correction.

SINK-FP ADDENDUM COPY (PREREG_ADDENDUM_sinkfp.md). Copied from the frozen day1/kvsim.py
(icml27-topic-search@1bf653b) and extended with two flag-gated options; with the defaults
(sink=0, corr in {'none','taylor'}) every code path is the frozen one (checked by test_kvsim.py):
- '-sinkfp' in a config name (QCfg.sink = G): key/value positions j < G (the first G-token block,
  i.e. the attention-sink tokens) are never quantized: they always use the bf16 K/V and get no
  correction.  Quantized iff  sink <= j < n_q(t).
- '+selfc' (corr='selfc'): self-consistent correction c_tj = b_tj * (1 - 2 p^_tj), where b_tj is the
  Taylor bias below and p^_tj is the softmax of the full row with b subtracted from quantized keys
  (one extra softmax; p^ is the attention probability after the frozen correction).

Registered as a transformers AttentionInterface ("kvsim"). Batch size 1 only.

Semantics (frozen in PREREG.md):
- Key position j is "quantized" for a query at position t iff the token block of j
  (blocks of G tokens aligned at position 0) is complete and ends at or before t+1-R,
  i.e. j < n_q(t) = floor(max(t+1-R, 0)/G)*G.  Everything else (the KIVI full-precision
  residual window, between R and R+G-1 most recent tokens) uses the bf16 K/V.
- Quantizers (asymmetric round-to-nearest, fp32 scale/zero-point):
    kivi: keys per-channel over each block of G tokens; values per-token over groups of G channels.
    tok : keys and values per-token over groups of G channels.
- Correction (Tuncer et al., arXiv 2605.26266, Eq. 13/15, second-order Taylor):
    b_tj = s^2/24 * sum_c q_tc^2 * Delta_jc^2,  s = attention scaling (1/sqrt(d));
  subtracted from the logits of quantized keys only.
- Baselines: 'offset' subtracts a tuned scalar beta from quantized-key logits;
  'temp' divides all logits by a tuned temperature tau.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F


@dataclass
class QCfg:
    name: str = "fp"
    quant: str | None = None      # None | 'kivi' | 'tok'
    bits: int = 16
    group: int = 32
    residual: int = 128
    corr: str = "none"            # 'none' | 'taylor' | 'selfc' (addendum)
    sink: int = 0                 # addendum: leading positions kept full precision (0 = frozen behaviour)
    offset: float = 0.0           # scalar subtracted from quantized-key logits
    temp: float = 1.0             # all logits divided by temp

    @property
    def quantized(self) -> bool:
        return self.quant is not None


def parse_cfg(name: str, tuned: dict | None = None) -> QCfg:
    """Names: 'fp' or '<kivi|tok>-<bits>-g<G>[-sinkfp][+corr|+selfc|+offset|+temp]'."""
    if name == "fp":
        return QCfg(name="fp")
    base, _, suffix = name.partition("+")
    parts = base.split("-")
    if len(parts) == 4 and parts[3] == "sinkfp":
        quant, bits, g = parts[:3]
        sink = True
    else:
        quant, bits, g = parts
        sink = False
    cfg = QCfg(name=name, quant=quant, bits=int(bits), group=int(g[1:]))
    if sink:
        cfg.sink = cfg.group
    if suffix == "corr":
        cfg.corr = "taylor"
    elif suffix == "selfc":
        cfg.corr = "selfc"
    elif suffix == "offset":
        cfg.offset = float(tuned["offset"][base])
    elif suffix == "temp":
        cfg.temp = float(tuned["temp"][base])
    elif suffix:
        raise ValueError(name)
    return cfg


def quant_lastdim(x: torch.Tensor, bits: int):
    """Asymmetric RTN over the last dim. Returns (dequantized, step) with step broadcastable."""
    mn = x.amin(dim=-1, keepdim=True)
    mx = x.amax(dim=-1, keepdim=True)
    levels = 2 ** bits - 1
    step = ((mx - mn) / levels).clamp_min(1e-8)
    q = torch.round((x - mn) / step).clamp_(0, levels)
    return q * step + mn, step


def quant_keys(k: torch.Tensor, cfg: QCfg):
    """k: [KVH, n, D] fp32, n multiple of G. Returns (k_dq, step2 [KVH, n, D] fp32)."""
    kvh, n, d = k.shape
    g = cfg.group
    if cfg.quant == "kivi":
        blocks = k.view(kvh, n // g, g, d).transpose(-1, -2)          # [KVH, nb, D, G]
        dq, step = quant_lastdim(blocks, cfg.bits)                     # step [KVH, nb, D, 1]
        dq = dq.transpose(-1, -2).reshape(kvh, n, d)
        step2 = (step.squeeze(-1) ** 2).repeat_interleave(g, dim=1)    # [KVH, n, D]
    elif cfg.quant == "tok":
        gg = min(g, d)
        grp = k.view(kvh, n, d // gg, gg)
        dq, step = quant_lastdim(grp, cfg.bits)                        # step [KVH, n, D/gg, 1]
        dq = dq.reshape(kvh, n, d)
        step2 = (step ** 2).expand(-1, -1, -1, gg).reshape(kvh, n, d)
    else:
        raise ValueError(cfg.quant)
    return dq, step2


def quant_values(v: torch.Tensor, cfg: QCfg):
    """Per-token values over groups of G channels (both quantizers)."""
    kvh, n, d = v.shape
    gg = min(cfg.group, d)
    dq, _ = quant_lastdim(v.view(kvh, n, d // gg, gg), cfg.bits)
    return dq.reshape(kvh, n, d)


class Store:
    """Per-layer quantized prefix (dequantized K/V in model dtype + bf16 Delta^2 for keys)."""

    def __init__(self):
        self.n = 0
        self.k = None
        self.v = None
        self.s2 = None

    def extend(self, k_fp: torch.Tensor, v_fp: torch.Tensor, n_target: int, cfg: QCfg):
        # k_fp/v_fp: [KVH, kv_len, D] (model dtype)
        if n_target <= self.n:
            return
        a, b = self.n, n_target
        kd, s2 = quant_keys(k_fp[:, a:b].float(), cfg)
        vd = quant_values(v_fp[:, a:b].float(), cfg)
        kd, vd = kd.to(k_fp.dtype), vd.to(v_fp.dtype)
        s2 = s2.to(torch.bfloat16)   # Delta^2 storage; 0.4% relative precision is ample for the correction
        if self.k is None:
            self.k, self.v, self.s2 = kd, vd, s2
        else:
            self.k = torch.cat([self.k, kd], 1)
            self.v = torch.cat([self.v, vd], 1)
            self.s2 = torch.cat([self.s2, s2], 1)
        self.n = n_target


@dataclass
class SimState:
    mode: str = "fast"             # 'fast' (sdpa, fp) | 'sim' | 'diag'
    cfg: QCfg = field(default_factory=QCfg)
    stores: dict = field(default_factory=dict)
    q_chunk: int = 512
    diag_cfgs: list = field(default_factory=list)
    diag_out: list = field(default_factory=list)   # filled in diag mode
    diag_queries: int = 256
    diag_exact_queries: int = 8

    def reset(self, cfg: QCfg | None = None, mode: str | None = None):
        if cfg is not None:
            self.cfg = cfg
        if mode is not None:
            self.mode = mode
        self.stores = {}


STATE = SimState()


def n_quantized(t: torch.Tensor, cfg: QCfg) -> torch.Tensor:
    """Quantized-prefix length for query positions t (int64 tensor)."""
    return torch.div((t + 1 - cfg.residual).clamp_min(0), cfg.group, rounding_mode="floor") * cfg.group


def taylor_bias(q: torch.Tensor, s2: torch.Tensor, scaling: float) -> torch.Tensor:
    """q: [H, nq, D] fp32, s2: [H, n, D] fp32 -> [H, nq, n]."""
    return torch.matmul(q * q, s2.transpose(-1, -2)) * (scaling * scaling / 24.0)


def exact_bias(q: torch.Tensor, s2: torch.Tensor, scaling: float) -> torch.Tensor:
    """sum_c log(sinh(a)/a), a = s*|q_c|*Delta_jc/2  (paper Eq. 12). Small inputs only."""
    out = []
    for h in range(q.shape[0]):   # per head to bound memory
        a = (scaling * q[h].double().abs()).unsqueeze(1) * s2[h].double().sqrt().unsqueeze(0) / 2.0  # [nq, n, D]
        a = a.clamp_min(1e-8)
        a2 = a * a
        series = a2 / 6.0 - a2 * a2 / 180.0 + a2 * a2 * a2 / 2835.0
        val = torch.where(a < 0.05, series, torch.log(torch.sinh(a) / a))
        out.append(val.sum(-1).float())
    return torch.stack(out)


def _expand(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    return x if n_rep == 1 else x.repeat_interleave(n_rep, dim=0)


def _sim_attention(q, k_fp, v_fp, store: Store, cfg: QCfg, qpos, scaling, n_rep):
    """q: [H, nq, D]; k_fp/v_fp: [KVH, kv, D]. Returns out [H, nq, D] fp32.

    Grouped-query form: query heads h = g*n_rep + r share kv head g (HF repeat_kv order)."""
    H, nq, D = q.shape
    kvh, kv = k_fp.shape[0], k_fp.shape[1]
    qf = q.float().reshape(kvh, n_rep * nq, D)
    kf, vf = k_fp.float(), v_fp.float()
    logits = torch.matmul(qf, kf.transpose(-1, -2)) * scaling              # [KVH, n_rep*nq, kv]
    rpos = qpos.repeat(n_rep)                                              # row positions
    jpos = torch.arange(kv, device=q.device)
    causal = jpos[None, :] <= rpos[:, None]
    nq_pref = store.n if cfg.quantized else 0
    qmask = None
    if nq_pref > 0:
        lq = torch.matmul(qf, store.k.float().transpose(-1, -2)) * scaling   # [KVH, rows, n]
        if cfg.corr == "taylor":
            lq = lq - taylor_bias(qf, store.s2.float(), scaling)
        elif cfg.corr == "selfc":
            b_sc = taylor_bias(qf, store.s2.float(), scaling)
            lq = lq - b_sc
        if cfg.offset:
            lq = lq - cfg.offset
        qmask = jpos[None, :nq_pref] < n_quantized(rpos, cfg)[:, None]
        if cfg.sink:
            qmask = qmask & (jpos[None, :nq_pref] >= cfg.sink)
        logits[:, :, :nq_pref] = torch.where(qmask, lq, logits[:, :, :nq_pref])
        del lq
        if cfg.corr == "selfc":
            # p^ = attention after the frozen (Taylor) correction; add back 2 p^ b on quantized keys
            p_hat = torch.softmax((logits / cfg.temp).masked_fill(~causal, float("-inf")), dim=-1)
            logits[:, :, :nq_pref] = logits[:, :, :nq_pref] + torch.where(
                qmask, 2.0 * p_hat[:, :, :nq_pref] * b_sc, torch.zeros((), device=logits.device))
            del p_hat, b_sc
    if cfg.temp != 1.0:
        logits = logits / cfg.temp
    logits = logits.masked_fill(~causal, float("-inf"))
    p = torch.softmax(logits, dim=-1)
    del logits
    if qmask is None:
        out = torch.matmul(p, vf)
    else:
        out = torch.matmul(p[:, :, :nq_pref] * qmask, store.v.float())
        p[:, :, :nq_pref] = p[:, :, :nq_pref] * (~qmask)
        out = out + torch.matmul(p, vf)
    return out.reshape(H, nq, D)


RANK_EDGES = (1, 4, 16, 64, 256)   # rank bins: [1], [2-4], [5-16], [17-64], [65-256], >256


def _diag(q, k_fp, v_fp, qpos, scaling, n_rep, layer_idx):
    """Phenomenon stats on a query subset (fp forward unaffected). Appends dicts to STATE.diag_out."""
    H, nq, D = q.shape
    kv = k_fp.shape[1]
    sel = torch.arange(max(0, nq - STATE.diag_queries), nq, device=q.device)
    qs, ps = q[:, sel].float(), qpos[sel]
    kf = _expand(k_fp, n_rep).float()
    vf = _expand(v_fp, n_rep).float()
    jpos = torch.arange(kv, device=q.device)
    causal = jpos[None, :] <= ps[:, None]
    l_fp = (torch.matmul(qs, kf.transpose(-1, -2)) * scaling).masked_fill(~causal, float("-inf"))
    p_fp = torch.softmax(l_fp, -1)
    o_fp = torch.matmul(p_fp, vf)
    ent = -(p_fp * torch.log(p_fp.clamp_min(1e-30))).sum(-1)          # [H, nq]
    # rank of each key under fp logits (1 = largest), per query
    order = torch.argsort(l_fp, dim=-1, descending=True)
    rank = torch.empty_like(order)
    rank.scatter_(-1, order, torch.arange(1, kv + 1, device=q.device).expand_as(order))
    for cfg in STATE.diag_cfgs:
        n_store = int(n_quantized(torch.tensor(kv - 1), cfg))
        if n_store == 0:
            continue
        kd, s2 = quant_keys(k_fp[:, :n_store].float(), cfg)
        vd = quant_values(v_fp[:, :n_store].float(), cfg)
        kd, s2, vd = _expand(kd, n_rep), _expand(s2, n_rep), _expand(vd, n_rep)
        qmask = jpos[None, :n_store] < n_quantized(ps, cfg)[:, None]
        if cfg.sink:
            qmask = qmask & (jpos[None, :n_store] >= cfg.sink)
        lq_raw = torch.matmul(qs, kd.transpose(-1, -2)) * scaling
        b = taylor_bias(qs, s2, scaling)
        rec = {"layer": layer_idx, "cfg": cfg.name}
        delta = (lq_raw - l_fp[:, :, :n_store]).masked_fill(~qmask, 0.0)
        cnt = qmask.sum().clamp_min(1)
        # empirical vs predicted score-noise variance (uniform model sigma^2 = 2b)
        rec["noise_var_emp"] = ((delta ** 2).sum((1, 2)) / cnt).tolist()
        rec["noise_var_pred"] = ((2 * b).masked_fill(~qmask, 0.0).sum((1, 2)) / cnt).tolist()
        rec["noise_mean_emp"] = (delta.sum((1, 2)) / cnt).tolist()
        for tag, lq in (("q", lq_raw), ("c", lq_raw - b)):
            l = l_fp.clone()
            l[:, :, :n_store] = torch.where(qmask, lq, l[:, :, :n_store])
            p = torch.softmax(l, -1)
            pq = p[:, :, :n_store] * qmask
            p_rest = p.clone()
            p_rest[:, :, :n_store] = p[:, :, :n_store] * (~qmask)
            o = torch.matmul(pq, vd) + torch.matmul(p_rest, vf)
            mass = pq.sum(-1)                                                    # [H, nq]
            mass_fp = (p_fp[:, :, :n_store] * qmask).sum(-1)
            rec[f"dmass_{tag}"] = (mass - mass_fp).mean(-1).tolist()
            rec[f"dmass_pos_frac_{tag}"] = ((mass - mass_fp) > 0).float().mean(-1).tolist()
            rec[f"oerr_{tag}"] = ((o - o_fp).norm(dim=-1) / o_fp.norm(dim=-1).clamp_min(1e-12)).mean(-1).tolist()
            # by entropy tertile of the fp attention row (per head)
            q33 = torch.quantile(ent, torch.tensor([1 / 3, 2 / 3], device=q.device), dim=-1)  # [2, H]
            tert = (ent > q33[0][:, None]).long() + (ent > q33[1][:, None]).long()          # [H, nq]
            rec[f"dmass_by_entropy_{tag}"] = [
                [float(((mass - mass_fp)[h][tert[h] == i]).mean()) if (tert[h] == i).any() else float("nan")
                 for i in range(3)] for h in range(H)]
            # mean per-key Delta p by fp-logit rank bin (quantized keys only)
            dp = (p[:, :, :n_store] - p_fp[:, :, :n_store]).masked_fill(~qmask, 0.0)
            rk = rank[:, :, :n_store]
            bins, lo = [], 0
            for hi in list(RANK_EDGES) + [10 ** 9]:
                m = (rk > lo) & (rk <= hi) & qmask
                bins.append(float(dp[m].mean()) if m.any() else float("nan"))
                lo = hi
            rec[f"dp_by_rank_{tag}"] = bins
        # observed vs predicted log partition inflation over the quantized region (per head)
        lfq = l_fp[:, :, :n_store].masked_fill(~qmask, float("-inf"))
        lqq = lq_raw.masked_fill(~qmask, float("-inf"))
        has = qmask.any(-1)
        obs = torch.logsumexp(lqq, -1) - torch.logsumexp(lfq, -1)                    # [H, nq]
        pred = torch.logsumexp(lfq + b, -1) - torch.logsumexp(lfq, -1)
        rec["logZ_obs"] = obs[:, has].mean(-1).tolist()
        rec["logZ_pred"] = pred[:, has].mean(-1).tolist()
        # exact (sinh) vs Taylor on a small query subset
        ne = min(STATE.diag_exact_queries, qs.shape[1])
        sub = slice(qs.shape[1] - ne, qs.shape[1])
        be = exact_bias(qs[:, sub], s2, scaling)
        mt = qmask[sub]
        rec["bias_taylor_over_exact"] = (b[:, sub].masked_fill(~mt, 0).sum((1, 2)) /
                                         be.masked_fill(~mt, 0).sum((1, 2)).clamp_min(1e-12)).tolist()
        STATE.diag_out.append(rec)


def kvsim_attention(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
    """query [1,H,nq,D]; key/value [1,KVH,kv,D] (full cache). Returns ([1,nq,H,D], None)."""
    assert query.shape[0] == 1, "batch size 1 only"
    assert kwargs.get("sliding_window") is None, "sliding-window attention not supported"
    H, nq, D = query.shape[1:]
    kvh, kv = key.shape[1], key.shape[2]
    n_rep = H // kvh
    if scaling is None:
        scaling = 1.0 / math.sqrt(D)
    if STATE.mode == "fast":
        k = _expand(key[0], n_rep)
        v = _expand(value[0], n_rep)
        if nq == kv:
            out = F.scaled_dot_product_attention(query[0:1], k[None], v[None], is_causal=True, scale=scaling)
        else:
            qpos = torch.arange(kv - nq, kv, device=query.device)
            mask = torch.arange(kv, device=query.device)[None, :] <= qpos[:, None]
            out = F.scaled_dot_product_attention(query[0:1], k[None], v[None], attn_mask=mask, scale=scaling)
        return out.transpose(1, 2).contiguous(), None
    qpos_all = torch.arange(kv - nq, kv, device=query.device)
    q, k_fp, v_fp = query[0], key[0], value[0]
    layer = module.layer_idx
    if STATE.mode == "diag":
        out = torch.empty(H, nq, D, device=query.device, dtype=torch.float32)
        for a in range(0, nq, STATE.q_chunk):
            sl = slice(a, min(nq, a + STATE.q_chunk))
            out[:, sl] = _sim_attention(q[:, sl], k_fp, v_fp, Store(), QCfg(), qpos_all[sl], scaling, n_rep)
        with torch.no_grad():
            _diag(q, k_fp, v_fp, qpos_all, scaling, n_rep, layer)
        return out.to(query.dtype).transpose(0, 1)[None].contiguous(), None
    cfg = STATE.cfg
    store = STATE.stores.setdefault(layer, Store())
    if cfg.quantized:
        store.extend(k_fp, v_fp, int(n_quantized(qpos_all[-1:], cfg)[0]), cfg)
    out = torch.empty(H, nq, D, device=query.device, dtype=torch.float32)
    for a in range(0, nq, STATE.q_chunk):
        sl = slice(a, min(nq, a + STATE.q_chunk))
        out[:, sl] = _sim_attention(q[:, sl], k_fp, v_fp, store, cfg, qpos_all[sl], scaling, n_rep)
    return out.to(query.dtype).transpose(0, 1)[None].contiguous(), None


def register():
    from transformers import AttentionInterface
    AttentionInterface.register("kvsim", kvsim_attention)
