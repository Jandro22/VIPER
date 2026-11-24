"""telemetry.py - structured JSONL run telemetry + MoE expert-utilisation diagnostics (shared by train_gpu_ppo / train_gate / bc_gpu).

One compact JSON object per log interval. Fixed core fields (always present, null when not applicable):
  it, steps, elapsed_s, sps, level, dr_scale, succ_rate, ent, kl, aux_loss, moe_bal_loss, lr, plr_size
plus optional routing blocks, each {"mean": [per-expert mean routing weight], "eff_experts": exp(H(mean)),
"active_ratio": fraction of experts with mean weight > 0.5/E, "sample_entropy": mean per-sample routing entropy (nats)}:
  route_token (token experts), route_task (SoftMoE task experts), route_gate (learned-gate specialist weights)
Reading them:  eff_experts ~ 1 and low active_ratio -> COLLAPSE (one expert does everything).
               eff_experts ~ E and sample_entropy ~ ln(E) -> uniform, experts not specialising (router ignores the input).
               eff_experts ~ E but sample_entropy << ln(E) -> SPECIALISATION (each sample picks its own expert, usage stays balanced).
Pure torch/numpy: importable without the simulator DLLs."""
import json
import math
import os

CORE_FIELDS = ("it", "steps", "elapsed_s", "sps", "level", "dr_scale", "succ_rate", "ent", "kl", "aux_loss", "moe_bal_loss", "lr", "plr_size")
ROUTE_FIELDS = ("route_token", "route_task", "route_gate")


def _num(x):
    if x is None: return None
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def expert_summary(mean, sample_entropy=None):
    """mean: sequence of per-expert mean routing weights (sums to ~1) -> diagnostics dict"""
    m = [max(0.0, float(v)) for v in mean]
    tot = sum(m) or 1.0
    p = [v / tot for v in m]
    H = -sum(v * math.log(v) for v in p if v > 0)
    E = len(p)
    return {"mean": [round(v, 5) for v in p], "eff_experts": round(math.exp(H), 4),
            "active_ratio": round(sum(1 for v in p if v > 0.5 / E) / E, 4),
            "sample_entropy": None if sample_entropy is None else round(float(sample_entropy), 5)}


class JsonlLogger:
    """append-only JSONL writer; `path=None` makes every call a no-op so trainers can call it unconditionally"""

    def __init__(self, path, meta=None):
        self.path = path
        if path:
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
            self.f = open(path, "a", encoding="utf-8")
            if meta: self._write({"meta": meta})
        else:
            self.f = None

    def _write(self, rec):
        self.f.write(json.dumps(rec, separators=(",", ":"), allow_nan=False) + "\n"); self.f.flush()

    def log(self, **fields):
        if self.f is None: return
        rec = {k: _num(fields.get(k)) if k not in ("it",) else int(fields.get("it", 0)) for k in CORE_FIELDS}
        for k in ("steps", "level", "plr_size"):
            v = _num(fields.get(k)); rec[k] = None if v is None else int(v)
        for k in ROUTE_FIELDS:
            if fields.get(k) is not None: rec[k] = fields[k]
        for k, v in fields.items():                       # extra scalar fields (e.g. acc, loss for BC)
            if k not in rec and k not in ROUTE_FIELDS:
                rec[k] = _num(v) if not isinstance(v, (list, dict, str)) else v
        self._write(rec)

    def close(self):
        if self.f: self.f.close(); self.f = None


def probe_routing(net, obs, max_samples=1024):
    """Run the feature path once on `obs` ([..., 289]) with routing capture on; returns {'route_token':..., 'route_task':...}
    (only for token_moe nets). Safe next to CUDA graphs: it never touches captured buffers and restores the flags."""
    import torch
    if getattr(net, "architecture", "") != "token_moe": return {}
    obs = obs.reshape(-1, obs.shape[-1])[:max_samples]
    mods = [("route_token", net.enc), ("route_task", net.task_moe)]
    saved_bal = net.last_balance_loss
    was_training = net.training
    for _, m in mods:
        if m is not None: m.track_stats = True; m.last_route_stats = None
    try:
        with torch.no_grad():
            net.eval(); net.features(obs.float())
        out = {}
        for key, m in mods:
            st = None if m is None else m.last_route_stats
            if st is not None:
                out[key] = expert_summary(st["mean"].cpu().tolist(), float(st["sample_entropy"]))
        return out
    finally:
        for _, m in mods:
            if m is not None: m.track_stats = False
        net.last_balance_loss = saved_bal
        net.train(was_training)


def gate_summary(weights):
    """weights: [N, n_specialists] softmax gate outputs (torch tensor)"""
    import torch
    w = weights.detach().float().reshape(-1, weights.shape[-1])
    ent = -(w * torch.log(w.clamp_min(1e-9))).sum(-1).mean()
    return expert_summary(w.mean(0).cpu().tolist(), float(ent))


# ---------------------------------------------------------------------------------------------------------------------------
# config -> CLI defaults.  YAML configs are the flat `key: value` format read by common.load_config. Keys prefixed `cli_` set the
# default of the matching argparse flag (cli_envs -> --envs, cli_dr_start -> --dr-start), so one file reproduces a full command
# line while explicit CLI flags still win. An unknown `cli_` key is an error (typo guard).
def read_flat_yaml(path):
    cfg = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.split("#")[0].strip()
            if not line or ":" not in line: continue
            k, v = [x.strip() for x in line.split(":", 1)]
            for cast in (int, float):
                try:
                    v = cast(v); break
                except ValueError:
                    continue
            else:
                if v.lower() in ("true", "false"): v = v.lower() == "true"
            cfg[k] = v
    return cfg


def inject_config_defaults(ap, argv=None):
    """call after all ap.add_argument(...) and before ap.parse_args(): applies `cli_*` keys of --config as argparse defaults"""
    pre, _ = ap.parse_known_args(argv)
    path = getattr(pre, "config", None)
    if not path or not os.path.isfile(path): return {}
    cfg = read_flat_yaml(path)
    dests = {act.dest: act for act in ap._actions}
    applied = {}
    for k, v in cfg.items():
        if not k.startswith("cli_"): continue
        dest = k[4:]
        if dest not in dests or dest in ("help", "config"):
            raise SystemExit(f"{path}: unknown option key '{k}' (no --{dest.replace('_', '-')} flag)")
        applied[dest] = v
    if applied: ap.set_defaults(**applied)
    return applied
