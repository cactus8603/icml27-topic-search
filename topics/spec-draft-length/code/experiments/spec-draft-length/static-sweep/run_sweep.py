"""Timing sweep: llama.cpp speculative decoding, draft length conditions x model settings x tasks.

One fresh llama-server per (setting, repeat, condition). Batch 1 (-np 1), greedy, fixed max tokens.
Per request we store llama.cpp's own timings (predicted_n / predicted_ms / draft_n / draft_n_accepted),
the output text + sha256, and per-condition nvidia-smi snapshots (our GPU only; other users'
processes are listed so the analysis can flag contaminated runs).

Resumable: (setting, rep, cond) groups with a 'cond_done' row in events.jsonl are skipped.
Run under run_queued (launch.py) -- this script never picks a GPU; it uses CUDA_VISIBLE_DEVICES as given.
"""
import argparse, hashlib, json, os, random, signal, socket, subprocess, sys, time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import requests

TZ = ZoneInfo("Asia/Taipei")


def now():
    return datetime.now(TZ).strftime("%Y-%m-%d %H:%M:%S")


def gpu_snapshot(samples=3, gap=0.5):
    uuid = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    rows = []
    fields = ("uuid,name,utilization.gpu,memory.used,memory.total,clocks.sm,clocks.mem,clocks.max.sm,"
              "pstate,temperature.gpu,power.draw,clocks_throttle_reasons.active")
    for i in range(samples):
        try:
            out = subprocess.run(["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits",
                                  "-i", uuid], capture_output=True, text=True, timeout=15).stdout.strip()
            rows.append(dict(zip(fields.split(","), [v.strip() for v in out.split(",")])))
        except Exception as e:  # snapshot failures must not kill the timing run
            rows.append({"error": repr(e)})
        if i + 1 < samples:
            time.sleep(gap)
    return {"t": now(), "gpu": rows, "apps": gpu_apps()}


def gpu_apps():
    uuid = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=15).stdout
    except Exception as e:
        return {"error": repr(e)}
    apps = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 3 and parts[0] == uuid:
            apps.append({"pid": int(parts[1]), "mib": parts[2]})
    return apps


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def server_cmd(cfg, setting, cond, port):
    st = cfg["settings"][setting]
    c = cfg["conditions"][cond]
    cmd = [cfg["server_bin"], "-m", st["target"], "-ngl", "99", "-fa", "on", "-c", str(cfg["ctx"]),
           "-np", "1", "-t", str(cfg["threads"]), "--host", "127.0.0.1", "--port", str(port),
           "--no-webui", "--seed", "0"]
    if c["spec"]:
        cmd += ["--spec-type", "draft-simple", "-md", st["draft"], "-ngld", "99",
                "--spec-draft-n-max", str(c["n_max"]), "--spec-draft-n-min", str(c.get("n_min", 0)),
                "--spec-draft-p-min", str(c["p_min"])]
    return cmd


def wait_health(port, proc, timeout=600):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited rc={proc.returncode}")
        try:
            r = requests.get(f"http://127.0.0.1:{port}/health", timeout=5)
            if r.status_code == 200:
                return time.time() - t0
        except requests.RequestException:
            pass
        time.sleep(1)
    raise TimeoutError("server health timeout")


def complete(port, messages, max_tokens):
    base = f"http://127.0.0.1:{port}"
    prompt = requests.post(f"{base}/apply-template", json={"messages": messages}, timeout=60).json()["prompt"]
    body = {"prompt": prompt, "n_predict": max_tokens, "temperature": 0.0, "top_k": 1, "seed": 0,
            "cache_prompt": False, "stream": False}
    t0 = time.perf_counter()
    r = requests.post(f"{base}/completion", json=body, timeout=1800)
    wall = time.perf_counter() - t0
    r.raise_for_status()
    return r.json(), wall


def stop(proc):
    if proc.poll() is None:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(30)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--settings", nargs="*")
    ap.add_argument("--conditions", nargs="*")
    ap.add_argument("--repeats", type=int)
    ap.add_argument("--limit", type=int, help="smoke only: first N prompts per task")
    a = ap.parse_args()
    cfg = json.load(open(a.config))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    prompts = [json.loads(l) for l in open(cfg["prompts"])]
    if a.limit:
        seen = {}
        prompts = [p for p in prompts if seen.setdefault(p["task"], []).append(1) or len(seen[p["task"]]) <= a.limit]
    settings = a.settings or list(cfg["settings"])
    conds = a.conditions or list(cfg["conditions"])
    repeats = a.repeats or cfg["repeats"]
    ev_path = out / "events.jsonl"
    done = set()
    if ev_path.exists():
        for l in open(ev_path):
            e = json.loads(l)
            if e["kind"] == "cond_done":
                done.add((e["setting"], e["rep"], e["cond"]))
    ev = open(ev_path, "a")

    def log(**kw):
        kw["t"] = now()
        ev.write(json.dumps(kw, ensure_ascii=False) + "\n")
        ev.flush()

    log(kind="job_start", cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"), pid=os.getpid(),
        settings=settings, conds=conds, repeats=repeats, n_prompts=len(prompts), argv=sys.argv)
    t_start = time.time()
    max_s = 3600.0 * cfg.get("max_hours", 1e9)
    for setting in settings:
        for rep in range(repeats):
            order = list(conds)
            random.Random(f"{cfg['seed']}-{setting}-{rep}").shuffle(order)
            for cond in order:
                if (setting, rep, cond) in done:
                    continue
                if time.time() - t_start > max_s:  # GPU-hour budget guard: start no new condition
                    log(kind="budget_stop", setting=setting, rep=rep, cond=cond)
                    continue
                port = free_port()
                cmd = server_cmd(cfg, setting, cond, port)
                before = gpu_snapshot()
                (out / "server_logs").mkdir(exist_ok=True)
                slog = open(out / "server_logs" / f"{setting}.r{rep}.{cond}.log", "w")
                proc = subprocess.Popen(cmd, stdout=slog, stderr=subprocess.STDOUT, start_new_session=True)
                try:
                    load_s = wait_health(port, proc)
                    w, _ = complete(port, cfg["warmup_messages"], 32)  # discarded warm-up
                    for p in prompts:
                        apps = gpu_apps()
                        res, wall = complete(port, p["messages"], cfg["max_tokens"])
                        tm = res.get("timings", {})
                        text = res.get("content", "")
                        log(kind="req", setting=setting, rep=rep, cond=cond, id=p["id"], task=p["task"],
                            predicted_n=tm.get("predicted_n"), predicted_ms=tm.get("predicted_ms"),
                            prompt_n=tm.get("prompt_n"), prompt_ms=tm.get("prompt_ms"),
                            draft_n=tm.get("draft_n", 0), draft_n_accepted=tm.get("draft_n_accepted", 0),
                            stop_type=res.get("stop_type"), wall_s=wall,
                            text_sha256=hashlib.sha256(text.encode()).hexdigest(), text=text,
                            other_apps=[x for x in apps if isinstance(x, dict) and x.get("pid") != proc.pid]
                            if isinstance(apps, list) else apps)
                    stop(proc)
                    after = gpu_snapshot()
                    log(kind="cond_done", setting=setting, rep=rep, cond=cond, server_pid=proc.pid,
                        load_s=load_s, cmd=cmd, before=before, after=after)
                except Exception as e:
                    stop(proc)
                    log(kind="cond_failed", setting=setting, rep=rep, cond=cond, error=repr(e), cmd=cmd,
                        before=before)
                finally:
                    slog.close()
    log(kind="job_end")


if __name__ == "__main__":
    main()
