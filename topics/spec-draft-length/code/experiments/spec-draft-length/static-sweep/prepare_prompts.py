"""Build the frozen prompt set (seeded subsets) for the spec-draft-length static sweep.

prose = MT-Bench first turns from categories writing/roleplay/humanities/stem,
code  = HumanEval prompts, math = GSM8K test questions. N items per task, seed fixed.
Output: prompts.jsonl with id, task, messages, sha256 of the user text.
"""
import argparse, hashlib, json, random
from datasets import load_dataset

REVS = {
    "mt_bench": ("HuggingFaceH4/mt_bench_prompts", "e3a795c5e9a82ee40611c416b8a7786c73198991"),
    "humaneval": ("openai/openai_humaneval", "7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544"),
    "gsm8k": ("openai/gsm8k", "740312add88f781978c0658806c59bc2815b9866"),
}
PROSE_CATS = {"writing", "roleplay", "humanities", "stem"}


def build(n, seed):
    rows = []
    mt = load_dataset(REVS["mt_bench"][0], revision=REVS["mt_bench"][1], split="train")
    pool = sorted([r for r in mt if r["category"] in PROSE_CATS], key=lambda r: r["prompt_id"])
    for r in random.Random(f"{seed}-prose").sample(pool, n):
        rows.append(("prose", f"mtbench-{r['prompt_id']}", r["prompt"][0]))
    he = load_dataset(REVS["humaneval"][0], revision=REVS["humaneval"][1], split="test")
    for i in sorted(random.Random(f"{seed}-code").sample(range(len(he)), n)):
        r = he[i]
        text = ("Complete the following Python function. Return the full function in a Python code block.\n\n"
                f"```python\n{r['prompt']}```")
        rows.append(("code", r["task_id"].replace("/", "-"), text))
    gs = load_dataset(REVS["gsm8k"][0], "main", revision=REVS["gsm8k"][1], split="test")
    for i in sorted(random.Random(f"{seed}-math").sample(range(len(gs)), n)):
        text = gs[i]["question"] + "\n\nSolve the problem step by step, then give the final answer after '####'."
        rows.append(("math", f"gsm8k-test-{i}", text))
    out = []
    for task, pid, text in rows:
        out.append({"id": pid, "task": task, "messages": [{"role": "user", "content": text}],
                    "sha256": hashlib.sha256(text.encode()).hexdigest()})
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=15)
    ap.add_argument("--seed", type=int, default=20261209)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = build(a.n, a.seed)
    with open(a.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(len(rows), "prompts ->", a.out)
