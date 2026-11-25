"""Tests for the research tooling: bc_gpu.py, telemetry.py (JSONL schema + routing stats), analyze_run.py, train/configs/dr_*.yaml.
Pure python by default (no simulator DLL needed; the C extension is stubbed for the --help checks).  `--gpu` adds a ~15 s real GPU BC smoke
run (needs bindings/cuda/viper_cuda_env.dll + a CUDA device) that checks finite loss, accuracy climb and checkpoint save/load.
usage: python train/test_research_tools.py [--gpu]"""
import contextlib, io, json, os, re, runpy, subprocess, sys, tempfile, types

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from models.entity_attention import ViperNet
import telemetry as tl
import analyze_run as ar

fails = 0


def check(name, ok, extra=""):
    global fails
    fails += 0 if ok else 1
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {extra}")


def stub_binding():
    try:
        import viper_binding  # noqa: F401
    except Exception:
        stub = types.ModuleType("viper_binding"); stub.build_id = lambda: "stub"; stub.OBS_DIM = 289; stub.ACT_BINS = [11, 11, 7, 5, 2, 5, 4]
        stub.ACT_BRANCHES = 7; stub.PRIV_DIM = 16
        sys.modules["viper_binding"] = stub


def run_help(script):
    buf, code, old = io.StringIO(), None, sys.argv
    sys.argv = [script, "--help"]
    try:
        with contextlib.redirect_stdout(buf): runpy.run_path(os.path.join(HERE, script), run_name="__main__")
    except SystemExit as e:
        code = e.code
    finally:
        sys.argv = old
    return code, buf.getvalue()


# ---- 1. --help of every tool ----
stub_binding()
code, out = run_help("bc_gpu.py")
want = ("--scenario", "--level", "--dr-scale", "--envs", "--horizon", "--minutes", "--crit-weight", "--beta-start", "--beta-end", "--lr-hi", "--lr-lo",
        "--init", "--out", "--fast-net", "--mlp-net", "--moe", "--legacy-net", "--log-jsonl")
check("bc_gpu.py --help exits 0 and lists every requested flag", code == 0 and all(f in out for f in want), f"(missing {[f for f in want if f not in out]})")
for script in ("train_gpu_ppo.py", "train_gate.py"):
    code, out = run_help(script)
    check(f"{script} --help lists --log-jsonl", code == 0 and "--log-jsonl" in out)
import bc_gpu
for bad in (["--dr-scale", "0.1", "0.2", "0.3"], ["--dr-scale", "0.9", "0.1"], ["--dr-scale", "1.5"], ["--moe", "--legacy-net"]):
    try:
        with contextlib.redirect_stderr(io.StringIO()): bc_gpu.parse_args(bad)
        ok = False
    except SystemExit:
        ok = True
    check(f"bc_gpu rejects invalid arguments {bad}", ok)
a = bc_gpu.parse_args(["--dr-scale", "0.0", "1.0"])
check("bc_gpu defaults match the spec", (a.envs, a.horizon, a.crit_weight, a.beta_start, a.beta_end, a.lr_hi, a.lr_lo) == (4096, 16, 8.0, 0.0, 0.35, 5e-4, 5e-5) and a.dr_scale == [0.0, 1.0])
dev = torch.device("cpu")
for flags, arch, gru in ((["--fast-net"], "token_moe", True), (["--mlp-net"], "token_moe", False), (["--legacy-net", "--fast-net"], "legacy", True)):
    n = bc_gpu.build_student(bc_gpu.parse_args(flags), dev)
    check(f"bc_gpu builds {flags}", n.architecture == arch and n.use_gru == gru)

# ---- 2. routing stats do not change the network output ----
torch.manual_seed(0)
net = ViperNet.fast().eval()
obs = torch.randn(300, 289) * 0.3; obs[:, 17] = 0.0
obs[:, 12 + 0] = obs[:, 12 + 0]                                     # (slot valid flags are noise: fine for a smoke check)
with torch.no_grad(): ref = net.features(obs).clone()
st = tl.probe_routing(net, obs)
with torch.no_grad(): again = net.features(obs)
check("probe_routing leaves outputs and flags untouched", torch.equal(ref, again) and not net.enc.track_stats and not net.task_moe.track_stats)
check("probe_routing returns token + task blocks", set(st) == {"route_token", "route_task"}, f"({list(st)})")
for k, b in st.items():
    E = len(b["mean"])
    check(f"{k}: mean sums to 1, 1 <= eff <= E, 0 <= entropy <= ln E",
          abs(sum(b["mean"]) - 1) < 1e-3 and 1 - 1e-3 <= b["eff_experts"] <= E + 1e-3 and 0 <= b["sample_entropy"] <= np.log(E) + 1e-3, f"({b})")
check("legacy nets give no routing blocks", tl.probe_routing(ViperNet(hidden=64, d=32, ctx=64, trunk=128, priv=64, architecture="legacy"), obs) == {})
c = tl.expert_summary([1.0, 0, 0, 0]); u = tl.expert_summary([.25] * 4)
check("collapsed vs uniform effective-expert count", abs(c["eff_experts"] - 1) < 1e-3 and abs(u["eff_experts"] - 4) < 1e-3 and c["active_ratio"] == 0.25 and u["active_ratio"] == 1.0)
check("verdicts", ar.verdict(c) == "COLLAPSED" and ar.verdict(tl.expert_summary([.25] * 4, np.log(4))) == "UNIFORM"
      and ar.verdict(tl.expert_summary([.3, .3, .2, .2], 0.4)) == "SPECIALISED")

# ---- 3. JSONL schema + analyze_run on synthetic logs ----
with tempfile.TemporaryDirectory() as d:
    p = os.path.join(d, "run.jsonl"); lg = tl.JsonlLogger(p, meta={"tool": "synthetic"})
    for i in range(1, 31):
        dr = min(1.0, 0.1 * (i // 6))
        lg.log(it=i * 10, steps=i * 1_000_000, elapsed_s=i * 20.0, sps=500_000.0 + i, level=2, dr_scale=dr, succ_rate=min(0.9, 0.3 + 0.02 * i),
               ent=float("nan") if i == 3 else 4.5, kl=0.001, aux_loss=0.05, moe_bal_loss=0.01, lr=1e-4, plr_size=100 * i,
               route_token=tl.expert_summary([0.25, 0.25, 0.3, 0.2], 0.5), route_task=tl.expert_summary([0.95, 0.03, 0.01, 0.01], 0.2))
    lg.close()
    lines = [json.loads(x) for x in open(p, encoding="utf-8")]
    rows = lines[1:]
    core_ok = all(all(k in r for k in tl.CORE_FIELDS) for r in rows)
    check("every JSONL row carries the core fields", core_ok and "meta" in lines[0])
    check("NaN is written as null (strict JSON)", rows[2]["ent"] is None and all(isinstance(r["it"], int) and isinstance(r["plr_size"], int) for r in rows))
    s = ar.summarise(p)
    check("analyze summary: peak/final/wall/SPS", abs(s["peak"] - 0.9) < 1e-9 and abs(s["final"] - 0.88) < 1e-9 and abs(s["wall_s"] - 600) < 1e-6 and 5e5 < s["sps_med"] < 5.1e5)
    check("analyze summary: dr_scale progression", s["dr"].startswith("0 > 0.1 > 0.2") and s["dr"].count(">") >= 4, f"({s['dr']})")
    check("analyze summary: collapse detection", ar.verdict(s["routes"]["route_task"]) == "COLLAPSED" and ar.verdict(s["routes"]["route_token"]) != "COLLAPSED")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf): ar.main([p])
    check("analyze_run prints the table and utilisation block", "peak" in buf.getvalue() and "route_task" in buf.getvalue() and "COLLAPSED" in buf.getvalue())
    with open(os.path.join(d, "bad.jsonl"), "w") as f: f.write("{not json}\n")
    try:
        ar.read_jsonl(os.path.join(d, "bad.jsonl")); bad = False
    except SystemExit:
        bad = True
    check("invalid JSONL is reported", bad)
    # real train-loop-style dict from a checkpoint: Soft-MoE kind detection
    ck = os.path.join(d, "moe.pt"); torch.save({"model": net.state_dict()}, ck)
    check("checkpoint kind detection (soft-moe / gate / other)", ar.checkpoint_kind(torch.load(ck, weights_only=False)["model"]) == "softmoe"
          and ar.checkpoint_kind({"fc1.weight": 0, "gate.weight": 0}) == "gate" and ar.checkpoint_kind({"x": 0}) == "other")
    legacy = ViperNet(hidden=64, d=32, ctx=64, trunk=128, priv=64, architecture="legacy")
    check("legacy checkpoint kind is rejected by the probe", ar.checkpoint_kind(legacy.state_dict()) == "other")

# ---- 4. YAML configs ----
cfg_dir = os.path.join(HERE, "configs")


def consumed(src_name):
    src = open(os.path.join(HERE, src_name), encoding="utf-8").read()
    return set(re.findall(r'\b(?:c|cfg)\.get\("([a-z_0-9]+)"', src)), set(re.findall(r'add_argument\("--([a-z0-9-]+)"', src))


ppo_keys, ppo_flags = consumed("train_gpu_ppo.py"); gate_keys, gate_flags = consumed("train_gate.py")
dr_flags = set(re.findall(r'add_argument\("--([a-z0-9-]+)"', open(os.path.join(HERE, "dr_curriculum.py"), encoding="utf-8").read()))
ppo_flags |= dr_flags; gate_flags |= dr_flags
for fname, keys, flags in (("dr_gate_mixed.yaml", gate_keys, gate_flags), ("dr_softmoe_mixed.yaml", ppo_keys, ppo_flags), ("dr_bvr_softmoe.yaml", ppo_keys, ppo_flags), ("dr_sead_softmoe.yaml", ppo_keys, ppo_flags)):
    cfg = tl.read_flat_yaml(os.path.join(cfg_dir, fname))
    unknown = [k for k in cfg if not (k.startswith("specialist_") or (k.startswith("cli_") and k[4:].replace("_", "-") in flags) or k in keys or k == "name")]
    check(f"{fname}: every key is consumed by the trainer (no typos)", not unknown, f"(unknown {unknown})")
    g = lambda k, dflt=None: cfg.get(k, dflt)
    ok = (0.0 <= cfg.get("cli_dr_start", -1) <= 0.25 and cfg.get("cli_dr_end") == 1.0 and cfg.get("cli_dr_step", 0) > 0 and 0 < cfg.get("cli_dr_thresh", 0) < 1
          and 0 < g("gamma", 0.99) < 1 and 0 < g("clip", 0.2) <= 0.2 and g("lr", 1e-4) <= 1e-4 and cfg.get("cli_epochs", 1) >= 1 and cfg.get("scenario") in ("mixed", "bvr", "sead"))
    check(f"{fname}: value ranges are sane / conservative", ok)
sm, bv, gt = (tl.read_flat_yaml(os.path.join(cfg_dir, f)) for f in ("dr_softmoe_mixed.yaml", "dr_bvr_softmoe.yaml", "dr_gate_mixed.yaml"))
check("dr_softmoe_mixed: 8192 x 16, 2 epochs, kl-frac 1.0, PLR + aux", (sm["cli_envs"], sm["cli_horizon"], sm["cli_epochs"], sm["cli_kl_frac"], sm["plr"], sm["aux_coef"] > 0) == (8192, 16, 2, 1.0, True, True) and sm["kl_coef"] == 0.02 and sm["cli_kl_refresh_iters"] == 60)
check("dr_bvr_softmoe: gamma 0.997 + symlog value + PLR + aux, scenario bvr", (bv["gamma"], bv["value_symlog"], bv["plr"], bv["aux_coef"] > 0, bv["scenario"]) == (0.997, True, True, True, "bvr"))
check("dr_gate_mixed: five specialists, thresh 0.65, step 0.1", all(f"specialist_{n}" in gt for n in ("traffic", "bvr", "wvr", "sead", "cas")) and gt["cli_dr_thresh"] == 0.65 and gt["cli_dr_step"] == 0.1)
# config defaults are applied, explicit flags win, typos are errors
import argparse
ap = argparse.ArgumentParser(); ap.add_argument("--config"); ap.add_argument("--envs", type=int, default=1); ap.add_argument("--horizon", type=int, default=2)
ap.add_argument("--kl-refresh-iters", type=int, default=0); ap.add_argument("--router-lr-mult", type=float); ap.add_argument("--router-init-std", type=float); ap.add_argument("--expert-noise", type=float); ap.add_argument("--epochs", type=int); ap.add_argument("--minibatches", type=int)
import dr_curriculum; dr_curriculum.add_args(ap); ap.add_argument("--kl-frac", type=float, default=0.25)
applied = tl.inject_config_defaults(ap, ["--config", os.path.join(cfg_dir, "dr_softmoe_mixed.yaml"), "--horizon", "7"])
ns = ap.parse_args(["--config", os.path.join(cfg_dir, "dr_softmoe_mixed.yaml"), "--horizon", "7"])
check("config injects defaults, CLI overrides them", ns.envs == 8192 and ns.horizon == 7 and ns.kl_frac == 1.0 and ns.dr_start == 0.15 and ns.dr_thresh == 0.60 and "envs" in applied)
with tempfile.TemporaryDirectory() as d:
    bad = os.path.join(d, "bad.yaml"); open(bad, "w").write("cli_envss: 4\n")
    ap2 = argparse.ArgumentParser(); ap2.add_argument("--config"); ap2.add_argument("--envs", type=int)
    try:
        tl.inject_config_defaults(ap2, ["--config", bad]); typo = False
    except SystemExit:
        typo = True
    check("unknown cli_ key is rejected", typo)

# ---- 5. optional real GPU smoke ----
if "--gpu" in sys.argv:
    with tempfile.TemporaryDirectory() as d:
        out, log = os.path.join(d, "bc.pt"), os.path.join(d, "bc.jsonl")
        r = subprocess.run([sys.executable, os.path.join(HERE, "bc_gpu.py"), "--scenario", "sead", "--level", "2", "--dr-scale", "0.0", "--fast-net", "--envs", "4096",
                            "--minutes", "0.25", "--log-every", "5", "--out", out, "--log-jsonl", log], capture_output=True, text=True, timeout=300)
        check("GPU smoke: bc_gpu exits 0 and reload is OK", r.returncode == 0 and "reload OK" in r.stdout, r.stderr[-300:] if r.returncode else "")
        if r.returncode == 0:
            rows = [json.loads(x) for x in open(log, encoding="utf-8")][1:]
            check("GPU smoke: finite loss everywhere", all(np.isfinite(x["loss"]) for x in rows) and len(rows) >= 3)
            check("GPU smoke: accuracy climbs", rows[-1]["acc"] > rows[0]["acc"] + 0.2 and rows[-1]["loss"] < rows[0]["loss"] * 0.8, f"(acc {rows[0]['acc']:.2f}->{rows[-1]['acc']:.2f})")
            ck = torch.load(out, map_location="cpu", weights_only=False)
            n2 = ViperNet.from_state_dict(ck["model"]); n2.load_state_dict(ck["model"], strict=True)
            check("GPU smoke: checkpoint loads strictly via from_state_dict", ck["steps"] > 0 and "route_task" in rows[-1])

print("RESEARCH TOOL TESTS:", "PASS" if fails == 0 else f"FAIL ({fails})")
sys.exit(1 if fails else 0)
