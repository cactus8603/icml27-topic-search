"""[claude] CPU unit tests for kvsim (run: python -m pytest -q test_kvsim.py)."""
import math

import torch

import kvsim
from kvsim import QCfg, Store, parse_cfg, n_quantized, quant_keys, quant_values, taylor_bias, exact_bias, _sim_attention

torch.manual_seed(0)


def naive(q, k, v, kd, vd, b, qpos, cfg, scaling, n_rep):
    H, nq, D = q.shape
    out = torch.zeros(H, nq, D, dtype=torch.float64)
    nqf = n_quantized(qpos, cfg) if cfg.quantized else torch.zeros_like(qpos)
    for h in range(H):
        g = h // n_rep
        for i in range(nq):
            t = int(qpos[i])
            ls, vs = [], []
            for j in range(t + 1):
                if j < int(nqf[i]):
                    l = float(q[h, i].double() @ kd[g, j].double()) * scaling
                    if b is not None:
                        l -= float(b[h, i, j])
                    l -= cfg.offset
                    vs.append(vd[g, j].double())
                else:
                    l = float(q[h, i].double() @ k[g, j].double()) * scaling
                    vs.append(v[g, j].double())
                ls.append(l / cfg.temp)
            p = torch.softmax(torch.tensor(ls, dtype=torch.float64), 0)
            out[h, i] = (p[:, None] * torch.stack(vs)).sum(0)
    return out


def test_n_quantized():
    cfg = QCfg(quant="kivi", bits=2, group=4, residual=8)
    t = torch.arange(0, 30)
    n = n_quantized(t, cfg)
    for ti, ni in zip(t.tolist(), n.tolist()):
        assert ni % 4 == 0 and ni <= max(ti + 1 - 8, 0) and ti + 1 - ni < 8 + 4


def test_quant_error_bounded():
    k = torch.randn(2, 64, 16)
    for name in ["kivi-2-g8", "tok-2-g8", "kivi-4-g32", "tok-3-g16"]:
        cfg = parse_cfg(name)
        kd, s2 = quant_keys(k, cfg)
        assert ((kd - k).abs() <= s2.sqrt() / 2 + 1e-5).all()
        vd = quant_values(k, cfg)
        assert (vd - k).abs().max() < (k.max() - k.min())


def test_taylor_vs_exact_small_steps():
    q = torch.randn(2, 3, 16)
    s2 = torch.rand(2, 5, 16) * 1e-2
    t = taylor_bias(q, s2, 0.25)
    e = exact_bias(q, s2, 0.25)
    assert torch.allclose(t, e, rtol=1e-3, atol=1e-7)


def test_bias_matches_uniform_noise_expectation():
    # E[exp(s + delta)] with delta = s*q.eps, eps_c ~ U(+-D_c/2) equals exp(s) * exp(exact_bias)
    d = 8
    q = torch.randn(1, 1, d, dtype=torch.float64)
    s2 = torch.rand(1, 1, d, dtype=torch.float64) * 4.0
    eps = (torch.rand(200000, d, dtype=torch.float64) - 0.5) * s2[0, 0].sqrt()
    delta = 0.3 * (eps @ q[0, 0])
    emp = torch.log(torch.exp(delta).mean())
    assert abs(float(emp) - float(exact_bias(q, s2, 0.3)[0, 0, 0])) < 0.01


def _setup(cfg, kv=40, H=4, kvh=2, D=8):
    q = torch.randn(H, kv, D)
    k = torch.randn(kvh, kv, D) * 2
    v = torch.randn(kvh, kv, D)
    return q, k, v


def test_grouped_matches_naive_all_cfgs():
    for name in ["fp", "kivi-2-g4", "kivi-2-g4+corr", "tok-2-g4+corr", "kivi-4-g8"]:
        cfg = parse_cfg(name)
        cfg.residual = 8
        q, k, v = _setup(cfg)
        qpos = torch.arange(40)
        st = Store()
        if cfg.quantized:
            st.extend(k, v, int(n_quantized(qpos[-1:], cfg)[0]), cfg)
        out = _sim_attention(q, k, v, st, cfg, qpos, 0.35, 2)
        b = None
        kd = vd = None
        if cfg.quantized:
            kd, vd = st.k, st.v
            if cfg.corr == "taylor":
                b = taylor_bias(q.float(), st.s2.float().repeat_interleave(2, 0), 0.35)
        ref = naive(q, k, v, kd, vd, b, qpos, cfg, 0.35, 2)
        assert torch.allclose(out.double(), ref, atol=1e-4), name


def test_offset_and_temp():
    for cfg in [QCfg(name="x", quant="kivi", bits=2, group=4, residual=8, offset=0.7),
                QCfg(name="y", quant="tok", bits=2, group=4, residual=8, temp=1.1)]:
        q, k, v = _setup(cfg)
        qpos = torch.arange(40)
        st = Store()
        st.extend(k, v, int(n_quantized(qpos[-1:], cfg)[0]), cfg)
        out = _sim_attention(q, k, v, st, cfg, qpos, 0.35, 2)
        ref = naive(q, k, v, st.k, st.v, None, qpos, cfg, 0.35, 2)
        assert torch.allclose(out.double(), ref, atol=1e-4)


def test_incremental_store_equals_oneshot():
    cfg = parse_cfg("kivi-2-g4")
    k = torch.randn(2, 40, 8)
    v = torch.randn(2, 40, 8)
    a, b = Store(), Store()
    a.extend(k, v, 16, cfg)
    a.extend(k, v, 32, cfg)
    b.extend(k, v, 32, cfg)
    assert torch.equal(a.k, b.k) and torch.equal(a.v, b.v) and torch.equal(a.s2, b.s2)


def test_fp_sim_matches_sdpa():
    q, k, v = _setup(QCfg())
    out = _sim_attention(q, k, v, Store(), QCfg(), torch.arange(40), 0.35, 2)
    ref = torch.nn.functional.scaled_dot_product_attention(
        q[None], k.repeat_interleave(2, 0)[None], v.repeat_interleave(2, 0)[None], is_causal=True, scale=0.35)[0]
    assert torch.allclose(out, ref, atol=1e-5)
