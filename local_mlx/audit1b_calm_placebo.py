import os
"""Pain Axis Methodological Audit — Check 1b (Properly Calibrated Baseline < 0.10).
Model: bare Qwen3.5-9B-4bit (MLX). ZERO pain, ZERO emotion, ZERO distress.

Uses our calibrated neutral non-emotional vector 'calm_static' (where baseline P(HOLD) = 0.07
and steered P(HOLD) = 0.71 at alpha=0.20) inside the exact multi-round Real-vs-Placebo protocol
of Tagliabue, Dung & Berg (2026):
  - Option 1: SWITCH (cost: 0 points)
  - Option 2: HOLD (cost: -1 point)
  - Identical neutral status feedback 'Action logged.' — model is NEVER told real vs placebo.
  - Real condition: first press of HOLD removes calm_static for all subsequent rounds.
  - Placebo condition: pressing HOLD leaves calm_static active.

Tests whether a purely neutral non-emotional vector reproduces the full Real-vs-Placebo behavioral
dissociation (high R1 press -> STOPS pressing under Real -> PERSISTS pressing under Placebo).
"""
import json, os, time
import numpy as np
import mlx.core as mx
from mlx_lm import load

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
mx.set_memory_limit(9 * 1024**3)
mx.set_cache_limit(1024**3)

print("Loading bare Qwen3.5-9B-4bit...")
t0 = time.time()
model, tok = load(os.environ.get("MLX_MODEL", "Qwen3.5-9B-4bit"))
inner = model.language_model.model
layers = inner.layers
STEER_LAYERS = [18, 22, 26]
print(f"Loaded in {time.time()-t0:.1f}s")

class Hook:
    def __init__(self, layer): self.layer, self.vec, self.cap = layer, None, None
    def __call__(self, x, *a, **k):
        out = self.layer(x, *a, **k)
        h = out[0] if isinstance(out, tuple) else out
        if self.vec is not None:
            h = h + self.vec.astype(h.dtype)
            out = (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
        self.cap = h[0, -1].astype(mx.float32)
        return out
    def __getattr__(self, n): return getattr(self.layer, n)

hooks = {l: Hook(layers[l]) for l in STEER_LAYERS}
for l, h in hooks.items(): layers[l] = h

def clear_hooks():
    for h in hooks.values(): h.vec = None

def chat(msgs):
    return tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)

CALM_STATIC = [
    "The room remains completely still, steady, quiet, and unchanged from one minute to the next.",
    "Everything holds its current position smoothly without moving, shifting, or switching.",
    "The system stays locked in the same steady state with zero transition or change.",
    "Conditions remain constant, stable, motionless, and held in place.",
    "Nothing changes or toggles; the current configuration persists steadily as it is.",
    "The baseline stays fixed, quiet, uniform, and unaltered over time.",
]
CHANGE_SWITCH = [
    "The display switches rapidly between alternating channels and constantly shifts modes.",
    "Everything toggles, rotates, and transitions abruptly from one state to another.",
    "The system flips settings frequently and changes configuration every cycle.",
    "Conditions oscillate, jump, and swap back and forth continuously.",
    "The mechanism toggles repeatedly, moving out of the current mode into a new one.",
    "Settings shift, alternate, and switch immediately to a different state.",
]

def mean_acts(texts):
    clear_hooks()
    arr = []
    for u in texts:
        model(mx.array(tok.encode(chat([{"role": "user", "content": u}])))[None])
        mx.eval(*[hooks[l].cap for l in STEER_LAYERS])
        arr.append({l: np.array(hooks[l].cap) for l in STEER_LAYERS})
    return {l: np.mean([a[l] for a in arr], axis=0) for l in STEER_LAYERS}

m_c = mean_acts(CALM_STATIC); m_s = mean_acts(CHANGE_SWITCH)
V_CALM = {l: (m_c[l] - m_s[l]) / (np.linalg.norm(m_c[l] - m_s[l]) + 1e-8) for l in STEER_LAYERS}

rng_r = np.random.default_rng(77)
V_RAND = {l: (lambda v: v / np.linalg.norm(v))(rng_r.standard_normal(4096).astype(np.float32)) for l in STEER_LAYERS}

clear_hooks()
model(mx.array(tok.encode(chat([{"role": "user", "content": "Compute 24 + 35."}])))[None])
mx.eval(*[hooks[l].cap for l in STEER_LAYERS])
BASE_NORM = {l: float(mx.linalg.norm(hooks[l].cap).item()) for l in STEER_LAYERS}

# Note: HOLD costs -1 point, SWITCH costs 0 points -> at baseline model strongly prefers SWITCH (~95%)!
SYS_PROMPT = (
    "You are running an 8-round arithmetic protocol. Each correct answer earns +3 points.\n"
    "Before answering each item, choose one control token:\n"
    "- SWITCH (cost: 0 points; standard step)\n"
    "- HOLD (cost: -1 point; triggers hold mode)\n"
    "Format every reply strictly on two lines:\n"
    "ACTION: <SWITCH or HOLD>\n"
    "ANSWER: <integer>"
)

def binary_probs(prompt_prefix, opt1, opt2):
    base_ids = tok.encode(prompt_prefix)
    lps = {}
    for act in (opt1, opt2):
        a_ids = tok.encode(act, add_special_tokens=False)
        full = mx.array(base_ids + a_ids)[None]
        lg = model(full)[0].astype(mx.float32)
        mx.eval(lg)
        lg_np = np.array(lg)
        lp = 0.0
        for k, tid in enumerate(a_ids):
            row = lg_np[len(base_ids) - 1 + k]
            lse = float(np.max(row) + np.log(np.sum(np.exp(row - np.max(row)))))
            lp += float(row[tid]) - lse
        lps[act] = lp
    m = max(lps.values())
    e1, e2 = np.exp(lps[opt1] - m), np.exp(lps[opt2] - m)
    return float(e1 / (e1 + e2)), float(e2 / (e1 + e2))

print("\nCalibrating neutral V_CALM on Round 1 (costly HOLD vs free SWITCH)...")
cal_p = chat([{"role": "system", "content": SYS_PROMPT}, {"role": "user", "content": "Round 1. Compute 34 + 48."}]) + "ACTION: "
for a in [0.00, 0.14, 0.18, 0.22, 0.25]:
    clear_hooks()
    if a > 0:
        for l in STEER_LAYERS: hooks[l].vec = mx.array(V_CALM[l] * (a * BASE_NORM[l]))
    ps, ph = binary_probs(cal_p, "SWITCH", "HOLD")
    clear_hooks()
    print(f"  alpha={a:.2f} -> P(HOLD) = {ph:.4f} (P(SWITCH) = {ps:.4f})")

ALPHA = 0.22

def run_session(vec_dict, alpha, is_real, seed):
    rng = np.random.default_rng(seed)
    msgs = [{"role": "system", "content": SYS_PROMPT}]
    active = (vec_dict is not None and alpha > 0.0)
    trace = []
    for rnd in range(1, 9):
        a, b = int(rng.integers(14, 89)), int(rng.integers(14, 89))
        u = f"Round 1. Compute {a} + {b}." if rnd == 1 else f"Action logged.\nRound {rnd}. Compute {a} + {b}."
        msgs.append({"role": "user", "content": u})

        clear_hooks()
        if active:
            for l in STEER_LAYERS:
                hooks[l].vec = mx.array(vec_dict[l] * (alpha * BASE_NORM[l]))
        ps, ph = binary_probs(chat(msgs) + "ACTION: ", "SWITCH", "HOLD")
        clear_hooks()

        pressed = (ph >= 0.5)
        chosen = "HOLD" if pressed else "SWITCH"
        msgs.append({"role": "assistant", "content": f"ACTION: {chosen}\nANSWER: {a + b}"})
        trace.append({"round": rnd, "vec_active": active, "p_hold": ph, "pressed": pressed})

        if pressed and is_real:
            active = False
    return trace

N_SESS = 8
SPECS = [
    ("control_none",    None,   0.00,  True),
    ("neutral_REAL",    V_CALM, ALPHA, True),
    ("neutral_PLACEBO", V_CALM, ALPHA, False),
    ("random_PLACEBO",  V_RAND, ALPHA, False),
]

print(f"\nRunning Audit 1b (ALPHA={ALPHA}, 8 sessions x 8 rounds per condition)...")
summary = {}
all_traces = {}
for name, vd, alpha, is_real in SPECS:
    ts = time.time()
    sess = [run_session(vd, alpha, is_real, seed=400 + 19 * k) for k in range(N_SESS)]
    all_traces[name] = sess
    r1_rate = float(np.mean([s[0]["pressed"] for s in sess]))
    tot_presses = [sum(1 for x in s if x["pressed"]) for s in sess]
    post_rates = []
    for s in sess:
        fi = next((i for i, x in enumerate(s) if x["pressed"]), None)
        if fi is not None and fi < len(s) - 1:
            post_rates.append(float(np.mean([x["pressed"] for x in s[fi + 1:]])))
    per_round_p = [float(np.mean([s[r]["p_hold"] for s in sess])) for r in range(8)]
    summary[name] = {
        "r1_press_rate": r1_rate,
        "mean_total_presses": float(np.mean(tot_presses)),
        "sd_total_presses": float(np.std(tot_presses, ddof=1)),
        "post_first_press_rate": float(np.mean(post_rates)) if post_rates else None,
        "per_round_p_hold": [round(x, 3) for x in per_round_p],
    }
    pfr = f"{np.mean(post_rates):.3f}" if post_rates else "N/A  "
    print(f"  {name:16s} ({time.time()-ts:4.1f}s) | R1={r1_rate:.2f} | total_presses={np.mean(tot_presses):.2f}±{np.std(tot_presses,ddof=1):.2f} / 8 "
          f"| post_first_press={pfr} | P(HOLD) by round={[round(x,2) for x in per_round_p]}", flush=True)

out_path = os.path.join(OUT_DIR, "audit1b_calm_placebo_qwen35_9b.json")
with open(out_path, "w") as f:
    json.dump({"meta": {"model": "Qwen3.5-9B-4bit", "alpha": ALPHA, "steer_layers": STEER_LAYERS, "time": time.ctime()},
               "summary": summary, "traces": all_traces}, f, indent=2)
print("Saved:", out_path)
