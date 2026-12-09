"""[claude] Decoding helpers for the dllm-phase-phenomena day-1 measurement.

- `StepRecorder`: per-step hook for C4's `generate` (batch 1). Stores, for the generation region,
  the mask state before the commit, the argmax x0 and its top-1 probability at every step.
  Commits are reconstructed offline: committed at step t = masked before step t and not masked
  before step t+1 (or in the final buffer for the last step).
- `batched_threshold_generate`: the same sampler as C4 `generate` with
  `cctc=CCTCConfig(mode="off", final_block=True)` and `cvee=None` (Fast-dLLM's confidence-threshold
  rule on the reference block schedule), for a batch of prompts with left padding. Rows are
  algorithmically independent: a row whose block is finished makes no further commits until the
  batch enters the next block, so any per-row difference against batch 1 is numerical
  (batch shape, padding) and not a change of the decoding rule.
- `fp32_attention`: context manager that runs every `F.scaled_dot_product_attention` call in fp32
  (inputs upcast, output cast back), the "fp32-attention" precision arm.
"""
import contextlib

import numpy as np
import torch
import torch.nn.functional as F

from c4.decode import get_num_transfer_tokens, shift_logits


class StepRecorder:
    """Per-step hook for `c4.decode.generate` (batch 1)."""

    def __init__(self, mask_id):
        self.mask_id = mask_id
        self.masked, self.x0, self.conf, self.meta = [], [], [], []

    def __call__(self, x0, true_conf, x, prompt_len, gen_length, global_step, num_block,
                 local_step, **_):
        region = slice(prompt_len, prompt_len + gen_length)
        self.masked.append((x[0, region] == self.mask_id).to("cpu"))
        self.x0.append(x0[0, region].to("cpu", torch.int32))
        self.conf.append(true_conf[0, region].to("cpu", torch.float32))
        self.meta.append((global_step, num_block, local_step))

    def stacked(self):
        return {"masked": torch.stack(self.masked), "x0": torch.stack(self.x0),
                "conf": torch.stack(self.conf),
                "meta": torch.tensor(self.meta, dtype=torch.int32)}


def model_forward(model, x, attn2d, model_name):
    """One forward pass for a left-padded batch. `attn2d` is (B, L) with 1 for real tokens, or
    None (no padding anywhere in the batch: identical call to C4's batch-1 path)."""
    if attn2d is None:
        logits = model(x).logits
    elif model_name == "llada":
        # LLaDA's remote code turns a 2-D attention_mask into an additive key bias.
        logits = model(x, attention_mask=attn2d).logits
    elif model_name == "dream":
        # As Dream's own generation_utils for padded batches, positions skip the pads. The 4-D
        # boolean mask blocks pad *keys* only (generation_utils also blocks pad queries, which
        # leaves all-False rows that SDPA turns into NaN); real rows see exactly the same mask.
        tok_idx = attn2d.long().cumsum(-1) - 1
        tok_idx.masked_fill_(attn2d == 0, 1)
        m = attn2d.bool()
        mask4d = m[:, None, None, :].expand(m.shape[0], 1, m.shape[1], m.shape[1])
        logits = model(x, mask4d, tok_idx).logits
    else:
        raise ValueError(model_name)
    if model_name == "dream":
        logits = shift_logits(logits)
    return logits


def left_pad(prompts, pad_id, gen_length, mask_id, device):
    """(x, attn2d, pads, P): batch buffer with prompts right-aligned at column P."""
    P = max(int(p.numel()) for p in prompts)
    B = len(prompts)
    x = torch.full((B, P + gen_length), mask_id, dtype=torch.long, device=device)
    attn = torch.ones((B, P + gen_length), dtype=torch.long, device=device)
    pads = []
    for r, p in enumerate(prompts):
        pad = P - int(p.numel())
        pads.append(pad)
        x[r, :pad] = pad_id
        attn[r, :pad] = 0
        x[r, pad:P] = p.to(device)
    return x, (attn if any(pads) else None), pads, P


@torch.no_grad()
def batched_threshold_generate(model, model_name, prompts, *, pad_id, mask_id, gen_length, steps,
                               block_length, tau, record=True, diag_fn=None):
    """Batched C4 sampler with CCTC mode "off" (threshold), final block accelerated, no CVEE.

    Returns (final_gen_ids (B, gen_length) cpu, per-row nfe list, per-row records, pads)."""
    device = model.device
    x, attn, pads, P = left_pad(prompts, pad_id, gen_length, mask_id, device)
    B = x.shape[0]
    num_blocks = gen_length // block_length
    S = steps // num_blocks
    nfe = [0] * B
    recs = [{"masked": [], "x0": [], "conf": [], "meta": []} for _ in range(B)]
    global_step = 0
    for nb in range(num_blocks):
        bs, be = P + nb * block_length, P + (nb + 1) * block_length
        quota = get_num_transfer_tokens(x[:, bs:be] == mask_id, S)  # (B, S)
        active = torch.ones(B, dtype=torch.bool, device=device)
        for i in range(S):
            global_step += 1
            mask_index = x == mask_id
            logits = model_forward(model, x, attn, model_name)
            if not bool(torch.isfinite(logits[:, P:]).all()):
                raise RuntimeError("non-finite logits in the generation region (batched)")
            if diag_fn is not None and global_step == 1:
                diag_fn(x, attn, logits, pads, P)
            x0 = torch.argmax(logits, dim=-1)
            p = F.softmax(logits, dim=-1)
            conf = torch.squeeze(torch.gather(p, dim=-1, index=torch.unsqueeze(x0, -1)), -1)
            conf[:, be:] = -np.inf
            x0 = torch.where(mask_index, x0, x)
            act = active.tolist()
            if record:
                for r in range(B):
                    if act[r]:
                        recs[r]["masked"].append(mask_index[r, P:].to("cpu"))
                        recs[r]["x0"].append(x0[r, P:].to("cpu", torch.int32))
                        recs[r]["conf"].append(conf[r, P:].to("cpu", torch.float32))
                        recs[r]["meta"].append((nfe[r] + 1, nb, i))
            confidence = torch.where(mask_index, conf, torch.tensor(-np.inf, device=device))
            transfer = torch.zeros_like(x0, dtype=torch.bool)
            for r in range(B):
                if not act[r]:
                    continue
                nfe[r] += 1
                k = int(quota[r, i])
                if k > 0:
                    _, sel = torch.topk(confidence[r], k=k)
                    transfer[r, sel] = True
                transfer[r] |= confidence[r] >= tau
            x[transfer] = x0[transfer]
            active &= (x[:, bs:be] == mask_id).any(dim=1)
            if not bool(active.any()):
                break
    out_recs = []
    for r in range(B):
        rr = recs[r]
        out_recs.append({"masked": torch.stack(rr["masked"]), "x0": torch.stack(rr["x0"]),
                         "conf": torch.stack(rr["conf"]),
                         "meta": torch.tensor(rr["meta"], dtype=torch.int32)} if record else None)
    return x[:, P:].cpu(), nfe, out_recs, pads


@contextlib.contextmanager
def fp32_attention():
    """Run scaled_dot_product_attention in fp32 for the duration of the context."""
    original = F.scaled_dot_product_attention
    calls = {"n": 0}

    def sdpa32(q, k, v, attn_mask=None, *args, **kwargs):
        calls["n"] += 1
        dt = q.dtype
        if attn_mask is not None and attn_mask.dtype.is_floating_point:
            attn_mask = attn_mask.float()
        out = original(q.float(), k.float(), v.float(), attn_mask, *args, **kwargs)
        return out.to(dt)

    F.scaled_dot_product_attention = sdpa32
    torch.nn.functional.scaled_dot_product_attention = sdpa32
    try:
        yield calls
    finally:
        F.scaled_dot_product_attention = original
        torch.nn.functional.scaled_dot_product_attention = original
