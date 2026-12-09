"""[claude] CPU tests: batched port == C4 generate (threshold mode), final-id reconstruction, and
the P1 origin logic on a hand-made trajectory. Run: python -m unittest test_day1 (from this dir)."""
import json
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "config.json").read_text())
sys.path.insert(0, CFG["c4_root"])
sys.path.insert(0, str(HERE))

import torch  # noqa: E402

from c4.cctc import CCTCConfig  # noqa: E402
from c4.decode import generate  # noqa: E402
from decoding import StepRecorder, batched_threshold_generate  # noqa: E402

V, MASK = 50, 49


class _Out:
    def __init__(self, logits):
        self.logits = logits


class ToyModel(torch.nn.Module):
    """Bidirectional toy LM: logits depend on every token (mean-pooled context + own embedding)."""

    def __init__(self):
        super().__init__()
        g = torch.Generator().manual_seed(0)
        self.emb = torch.nn.Parameter(torch.randn(V, 16, generator=g))
        self.out = torch.nn.Parameter(torch.randn(16, V, generator=g) * 3)
        self.device = torch.device("cpu")

    def forward(self, x, attention_mask=None):
        e = self.emb[x]
        if attention_mask is not None:
            w = attention_mask.float().unsqueeze(-1)
        else:
            w = torch.ones_like(e[..., :1])
        ctx = (e * w).sum(1, keepdim=True) / w.sum(1, keepdim=True)
        pos = torch.arange(x.shape[1]).float().unsqueeze(0).unsqueeze(-1) * 0.0
        return _Out(((e + ctx + pos) @ self.out).double().float())


class Tok:
    def decode(self, ids, skip_special_tokens=True):
        return " ".join(str(int(i)) for i in ids)


class T(unittest.TestCase):
    def test_batch1_equivalence_and_final(self):
        torch.manual_seed(1)
        m, tok = ToyModel(), Tok()
        for seed in range(5):
            g = torch.Generator().manual_seed(seed)
            prompt = torch.randint(0, 40, (7 + seed,), generator=g)
            rec = StepRecorder(MASK)
            res = generate(m, tok, prompt.unsqueeze(0), gen_length=32, steps=32, block_length=8,
                           mask_id=MASK, cctc=CCTCConfig(tau=0.3, mode="off", final_block=True),
                           cvee=None, traj_recorder=rec)
            ids, nfe, recs, _ = batched_threshold_generate(
                m, "llada", [prompt], pad_id=0, mask_id=MASK, gen_length=32, steps=32,
                block_length=8, tau=0.3, record=True)
            self.assertEqual(tok.decode(ids[0]), res.text)
            self.assertEqual(nfe[0], res.steps)
            st = rec.stacked()
            self.assertTrue(torch.equal(st["masked"], recs[0]["masked"]))
            from run_day1 import _final_ids
            self.assertEqual(_final_ids(None, tok, None, res, st, MASK).tolist(), ids[0].tolist())

    def test_batched_rows_independent_without_mask_effects(self):
        m = ToyModel()
        prompts = [torch.randint(0, 40, (6,)), torch.randint(0, 40, (9,))]
        ids, nfe, _, pads = batched_threshold_generate(
            m, "llada", prompts, pad_id=0, mask_id=MASK, gen_length=16, steps=16,
            block_length=8, tau=0.3, record=False)
        self.assertEqual(pads, [3, 0])
        for r, p in enumerate(prompts):
            one, n1, _, _ = batched_threshold_generate(
                m, "llada", [p], pad_id=0, mask_id=MASK, gen_length=16, steps=16,
                block_length=8, tau=0.3, record=False)
            self.assertEqual(one[0].tolist(), ids[r].tolist())
            self.assertEqual(n1[0], nfe[r])

    def test_p1_origin(self):
        from analyze import p1_item
        # 1 block of 4 positions, B=4, bins=2. A commits pos 0 (t0), pos 1+2 (t1), pos 3 (t2).
        masked = torch.tensor([[1, 1, 1, 1], [0, 1, 1, 1], [0, 0, 0, 1]], dtype=torch.bool)
        x0 = torch.tensor([[5, 6, 7, 8], [5, 6, 9, 8], [5, 6, 9, 8]], dtype=torch.int32)
        conf = torch.tensor([[0.95, 0.5, 0.5, 0.5], [1, 0.95, 0.5, 0.2], [1, 1, 1, 0.3]])
        tr = {"masked": masked, "x0": x0, "conf": conf, "final": torch.tensor([5, 6, 9, 8])}
        rows, div = p1_item(tr, [5, 6, 7, 8], set(), 4, 2, None, 0.9)
        self.assertTrue(div)
        self.assertEqual(len(rows), 3)  # t0 pos0, t1 pos1, t1 pos2 ; t2 excluded
        self.assertEqual([r["origin"] for r in rows], [False, False, True])
        self.assertEqual(rows[2]["phase"], 1)
        self.assertTrue(rows[2]["forced"])
        self.assertEqual(rows[2]["width"], 2)


if __name__ == "__main__":
    unittest.main()
