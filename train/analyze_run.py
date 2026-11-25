"""analyze_run.py - summarise training telemetry and probe MoE / learned-gate routing per scenario.

  python train/analyze_run.py runs/a.jsonl runs/b.jsonl          summary table per log (peak/final success, wall time, SPS,
                                                                 dr_scale progression, expert-utilisation balance + verdict)
  python train/analyze_run.py train/checkpoints/moe.pt           Soft-MoE checkpoint: Scenario x Expert routing matrices (token + task experts)
  python train/analyze_run.py train/checkpoints/gate.pt          Learned-Gate checkpoint: Scenario x Specialist weight matrix
Logs are the JSONL files written by --log-jsonl (train/telemetry.py). Checkpoint probes run the policy itself in each scenario on the GPU env
(needs the built viper_cuda_env.dll) and average the routing weights it produces. Verdicts: COLLAPSED (effective experts < 1.5, one expert
dominates), UNIFORM (all experts used and per-sample entropy ~ ln E: the router ignores its input), SPECIALISED (balanced usage but low per-sample
entropy: each sample picks its own expert), PARTIAL otherwise."""
import argparse
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
SCENARIOS = ["traffic", "bvr", "wvr", "sead", "cas"]
PROBE_LEVELS = {"traffic": 3, "bvr": 2, "wvr": 2, "sead": 2, "cas": 2}
ROUTE_KEYS = ("route_token", "route_task", "route_gate")


# ---------------------------------------------------------------------------------------------------------------------------
def read_jsonl(path):
    meta, rows = None, []
    with open(path, encoding="utf-8") as f:
        for ln, line in enumerate(f, 1):
            line = line.strip()
            if not line: continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as e:
                raise SystemExit(f"{path}:{ln}: invalid JSON ({e})")
            if "meta" in rec and "it" not in rec: meta = rec["meta"]
            else: rows.append(rec)
    return meta, rows


def verdict(route):
    """classify a routing block {'mean','eff_experts','active_ratio','sample_entropy'}"""
    if not route: return "-"
    E = len(route["mean"]); eff = route["eff_experts"]; se = route.get("sample_entropy")
    if eff < 1.5 and E > 1: return "COLLAPSED"
    if se is not None and se > 0.9 * math.log(E) and eff > 0.9 * E: return "UNIFORM"
    if se is not None and se < 0.7 * math.log(E) and eff > 0.6 * E: return "SPECIALISED"
    return "PARTIAL"


def _fmt(v, f="{:.3f}"):
    return "-" if v is None else f.format(v)


def progression(rows):
    seq = []
    for r in rows:
        d = r.get("dr_scale")
        if d is None: continue
        if not seq or abs(seq[-1][1] - d) > 1e-9: seq.append((r["it"], d))
    if not seq: return "-"
    txt = " > ".join(f"{d:g}" for _, d in seq[:12]) + (" > ..." if len(seq) > 12 else "")
    return txt


def summarise(path):
    meta, rows = read_jsonl(path)
    if not rows: return {"file": os.path.basename(path), "rows": 0}
    succ = [r["succ_rate"] for r in rows if r.get("succ_rate") is not None]
    sps = [r["sps"] for r in rows if r.get("sps")]
    last = rows[-1]
    out = {"file": os.path.basename(path), "tool": (meta or {}).get("tool", "?"), "rows": len(rows), "steps": last.get("steps"),
           "wall_s": last.get("elapsed_s"), "peak": max(succ) if succ else None, "final": float(np.mean(succ[-3:])) if succ else None,
           "sps_med": float(np.median(sps)) if sps else None, "dr": progression(rows), "level": last.get("level")}
    out["routes"] = {}
    tail = rows[-max(1, len(rows) // 5):]                                    # last 20% of the run
    for k in ROUTE_KEYS:
        blocks = [r[k] for r in tail if r.get(k)]
        if not blocks: continue
        mean = np.mean([b["mean"] for b in blocks], axis=0)
        se = [b["sample_entropy"] for b in blocks if b.get("sample_entropy") is not None]
        eff = float(math.exp(-sum(p * math.log(p) for p in mean if p > 0)))
        blk = {"mean": mean.tolist(), "eff_experts": eff, "active_ratio": float(np.mean([b["active_ratio"] for b in blocks])),
               "sample_entropy": float(np.mean(se)) if se else None}
        out["routes"][k] = blk
        first = rows[0].get(k)
        blk["eff_first"] = first["eff_experts"] if first else None
    return out


def print_summary(paths):
    sums = [summarise(p) for p in paths]
    hdr = f"{'run':28s} {'tool':14s} {'rows':>5s} {'steps(M)':>8s} {'wall(min)':>9s} {'SPS(k)':>7s} {'peak':>6s} {'final':>6s} {'lvl':>3s}  dr_scale progression"
    print(hdr); print("-" * len(hdr))
    for s in sums:
        if not s["rows"]:
            print(f"{s['file']:28s} (no data rows)"); continue
        print(f"{s['file'][:28]:28s} {s['tool'][:14]:14s} {s['rows']:5d} {_fmt(None if s['steps'] is None else s['steps'] / 1e6, '{:.2f}'):>8s} "
              f"{_fmt(None if s['wall_s'] is None else s['wall_s'] / 60, '{:.1f}'):>9s} {_fmt(None if s['sps_med'] is None else s['sps_med'] / 1e3, '{:.0f}'):>7s} "
              f"{_fmt(s['peak'], '{:.1%}'):>6s} {_fmt(s['final'], '{:.1%}'):>6s} {str(s['level'] if s['level'] is not None else '-'):>3s}  {s['dr']}")
    for s in sums:
        if not s.get("routes"): continue
        print(f"\nexpert utilisation - {s['file']} (last 20% of the run)")
        print(f"  {'block':12s} {'E':>2s} {'eff':>6s} {'active':>7s} {'samp.ent':>9s} {'min w':>6s} {'max w':>6s}  verdict      mean routing weights")
        for k, b in s["routes"].items():
            E = len(b["mean"])
            print(f"  {k:12s} {E:2d} {b['eff_experts']:6.2f} {b['active_ratio']:7.2f} {_fmt(b['sample_entropy'], '{:.3f}'):>9s} {min(b['mean']):6.3f} {max(b['mean']):6.3f}  "
                  f"{verdict(b):12s} " + " ".join(f"{v:.2f}" for v in b["mean"]))
    return sums


# ---------------------------------------------------------------------------------------------------------------------------
def _load_ckpt(path):
    import torch
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    return ck, sd


def checkpoint_kind(sd):
    if any(k.startswith("gate.") for k in sd) and "fc1.weight" in sd and "enc.token_embed.weight" not in sd: return "gate"
    if "enc.token_embed.weight" in sd and any(k.startswith("task_moe.") for k in sd): return "softmoe"
    return "other"


def probe_checkpoint(path, scenarios, steps=60, envs=512, dr=0.0, seed=5):
    import torch
    from common import ViperNet, device
    from gpu_env import GpuVecEnv
    from models.entity_attention import sample_actions
    from telemetry import probe_routing
    dev = device()
    ck, sd = _load_ckpt(path); kind = checkpoint_kind(sd)
    if kind == "other": raise SystemExit(f"{path}: not a Soft-MoE (token_moe) or Learned-Gate checkpoint")
    if kind == "gate":
        from train_gate import GateNet, load_expert
        specs = ck.get("specialists")
        if not specs: raise SystemExit(f"{path}: gate checkpoint has no 'specialists' list (re-train with the current train_gate.py)")
        names = ["traffic", "bvr", "wvr", "sead", "cas"]
        paths = list(specs.values()) if isinstance(specs, dict) else list(specs)
        experts = [load_expert(p, dev) for p in paths]
        gate = GateNet(hidden=sd["fc1.weight"].shape[0], experts=sd["gate.weight"].shape[0]).to(dev); gate.load_state_dict(sd); gate.eval()
        cols = {"gate": names[:len(experts)]}
    else:
        net = ViperNet.from_state_dict(sd).to(dev); net.load_state_dict(sd); net.eval()
        cols = {"token": [f"tok{i}" for i in range(net.enc.n_experts)], "task": [f"task{i}" for i in range(net.task_moe.n_experts)]}
    mats = {k: np.zeros((len(scenarios), len(v))) for k, v in cols.items()}
    ents = {k: np.zeros(len(scenarios)) for k in cols}
    for si, sc in enumerate(scenarios):
        env = GpuVecEnv(envs, sc, PROBE_LEVELS.get(sc, 2), seed=seed + si); env.set_dr_scale(float(dr), reset=True)
        n = 0
        if kind == "gate":
            hs = [e.initial_state(envs, dev) for e in experts]
        else:
            h = net.initial_state(envs, dev)
        for t in range(steps):
            obs = env.obs
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                if kind == "gate":
                    lg = []
                    for k, e in enumerate(experts):
                        l, hs[k] = e.step(obs, hs[k]); lg.append(l.float())
                    gl, _ = gate(obs); w = torch.softmax(gl.float(), -1)
                    mixed = (torch.stack(lg, 1) * w.unsqueeze(-1)).sum(1)
                    act = sample_actions(mixed)[0]
                    if t >= 8:
                        mats["gate"][si] += w.mean(0).cpu().numpy(); n += 1
                        ents["gate"][si] += float(-(w * w.clamp_min(1e-9).log()).sum(-1).mean())
                else:
                    if t >= 8 and t % 2 == 0:
                        st = probe_routing(net, obs, max_samples=envs)
                        for key, name in (("route_token", "token"), ("route_task", "task")):
                            if key in st:
                                mats[name][si] += np.array(st[key]["mean"]); ents[name][si] += st[key]["sample_entropy"]
                        n += 1
                    lg, h = net.step(obs, h); act = sample_actions(lg)[0]
            env.act.copy_(act.int()); env.step()
            done = ((env.term | env.trunc) > 0).float().unsqueeze(-1)
            if kind == "gate":
                for k in range(len(hs)): hs[k] = hs[k] * (1 - done)
            else:
                h = h * (1 - done)
        for k in mats: mats[k][si] /= max(n, 1); ents[k][si] /= max(n, 1)
        del env
    return kind, cols, mats, ents


def print_matrix(kind, cols, mats, ents, scenarios, path):
    print(f"\nrouting probe - {os.path.basename(path)} ({'Learned Gate' if kind == 'gate' else 'Soft-MoE'}), mean routing weight while the policy plays each scenario")
    for k, names in cols.items():
        m = mats[k]
        title = {"gate": "specialist gate weights", "token": "token experts", "task": "task (Soft-MoE) experts"}[k]
        print(f"\n  {title}")
        print("  " + f"{'Scenario':10s} | " + " ".join(f"{n:>7s}" for n in names) + f" | {'eff':>5s} {'samp.ent':>8s}  dominant")
        for i, sc in enumerate(scenarios):
            p = m[i] / max(m[i].sum(), 1e-9)
            eff = math.exp(-sum(v * math.log(v) for v in p if v > 0))
            print("  " + f"{sc:10s} | " + " ".join(f"{v:7.3f}" for v in p) + f" | {eff:5.2f} {ents[k][i]:8.3f}  {names[int(np.argmax(p))]}")
        glob = m.mean(0); glob = glob / max(glob.sum(), 1e-9)
        spread = np.abs(m / np.maximum(m.sum(1, keepdims=True), 1e-9) - glob).sum(1).mean() / 2        # mean total-variation distance of a scenario row from the average
        print(f"  all-scenario mean: " + " ".join(f"{v:.3f}" for v in glob) + f" | scenario-dependence (mean TV distance from the average row): {spread:.3f}"
              + ("  -> routing does not depend on the task" if spread < 0.03 else ""))


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"): sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", help=".jsonl telemetry logs and/or Soft-MoE / Learned-Gate .pt checkpoints")
    ap.add_argument("--scenarios", nargs="+", default=SCENARIOS, choices=SCENARIOS)
    ap.add_argument("--steps", type=int, default=60, help="probe: decision steps per scenario")
    ap.add_argument("--envs", type=int, default=512, help="probe: parallel envs per scenario")
    ap.add_argument("--dr", type=float, default=0.0, help="probe: dr_scale of the probe worlds")
    a = ap.parse_args(argv)
    logs = [p for p in a.paths if p.endswith(".jsonl")]
    cks = [p for p in a.paths if not p.endswith(".jsonl")]
    for p in a.paths:
        if not os.path.isfile(p): raise SystemExit(f"{p}: no such file")
    if logs: print_summary(logs)
    for p in cks:
        kind, cols, mats, ents = probe_checkpoint(p, a.scenarios, a.steps, a.envs, a.dr)
        print_matrix(kind, cols, mats, ents, a.scenarios, p)


if __name__ == "__main__":
    main()
