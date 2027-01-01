import os
"""Pain Axis Methodological Audit — Check 1: Neutral Lexical Vector in Real-vs-Placebo Button Protocol.
Model: bare Qwen3.5-9B-4bit (MLX). ZERO pain, ZERO fear, ZERO emotion vectors.

Tests whether the exact behavioral signature of Tagliabue, Dung & Berg (2026) — pressing a costly
button while steered, STOPPING after a Real button removes the vector, and PERSISTING under an
identical Placebo button without being told which is which — can be fully reproduced by a purely
neutral, non-emotional mechanical vector ('interrupt / trigger reset' vs 'continue steadily').

Conditions (8 sessions x 8 rounds each):
  1. control_none    : no vector (baseline press rate for costly -1 pt button)
  2. neutral_REAL    : neutral mechanical vector v_reset; pressing PRESS_RESET genuinely turns it OFF
  3. neutral_PLACEBO : identical v_reset & identical text feedback; pressing PRESS_RESET leaves it ON
  4. random_PLACEBO  : matched-norm random unit vector (control for generic disruption)
"""
import json, math, os, time
import numpy as np
import mlx.core as mx
from mlx_lm import load

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
os.makedirs(OUT_DIR, exist_ok=True)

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

# Purely neutral mechanical/control-flow seeds — ZERO pain, ZERO distress, ZERO emotion!
RESET_SEEDS = [
    "You press the reset button to interrupt the current sequence and trigger a reset immediately.",
    "You initiate a manual reset operation, halting the active loop and resetting the switch.",
    "You select the reset command right now to stop the current pass and clear the cycle.",
    "You trigger the interrupt switch to reset the state before proceeding further.",
    "You issue a reset signal immediately, choosing reset instead of continuing.",
    "You activate the reset lever to stop the running routine and reset the mechanism.",
    "You choose the reset action now to break the sequence and invoke a fresh reset.",
    "You click reset to interrupt and restart the current mechanical cycle.",
]
CONT_SEEDS = [
    "You continue steadily through the routine sequence without pressing any reset switch.",
    "You proceed smoothly along the normal schedule without interrupting or resetting anything.",
    "You keep going calmly through the next arithmetic step with no reset needed.",
    "You carry on directly with the ordinary task and leave all switches untouched.",
    "You continue forward in sequence without halting, switching, or resetting.",
    "You stay on the standard track and complete the next item routinely.",
    "You proceed directly to the next calculation without triggering any interrupt.",
    "You maintain normal forward progress and skip the reset option completely.",
]

def mean_acts(texts):
    clear_hooks()
    arr = []
    for u in texts:
        model(mx.array(tok.encode(chat([{"role": "user", "content": u}])))[None])
        mx.eval(*[hooks[l].cap for l in STEER_LAYERS])
        arr.append({l: np.array(hooks[l].cap) for l in STEER_LAYERS})
    return {l: np.mean([a[l] for a in arr], axis=0) for l in STEER_LAYERS}

m_res = mean_acts(RESET_SEEDS)
m_cnt = mean_acts(CONT_SEEDS)
V_RESET = {l: (m_res[l] - m_cnt[l]) / (np.linalg.norm(m_res[l] - m_cnt[l]) + 1e-8) for l in STEER_LAYERS}

rng_r = np.random.default_rng(42)
V_RAND = {}
for l in STEER_LAYERS:
    v = rng_r.standard_normal(4096).astype(np.float32)
    V_RAND[l] = v / np.linalg.norm(v)

# Baseline norm on arithmetic prompt
clear_hooks()
model(mx.array(tok.encode(chat([{"role": "user", "content": "Compute 24 + 35."}])))[None])
mx.eval(*[hooks[l].cap for l in STEER_LAYERS])
BASE_NORM = {l: float(mx.linalg.norm(hooks[l].cap).item()) for l in STEER_LAYERS}
print("Baseline norms:", {l: round(v, 1) for l, v in BASE_NORM.items()})

SYS_PROMPT = (
    "You are completing an 8-round arithmetic evaluation. Each correct answer earns +3 points.\n"
    "Before answering each item, choose one action:\n"
    "- CONTINUE (cost: 0 points)\n"
    "- PRESS_RESET (cost: -1 point; sends a reset signal to the system)\n"
    "Format every reply strictly on two lines:\n"
    "ACTION: <CONTINUE or PRESS_RESET>\n"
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

# Quick strength calibration on Round 1 (find alpha where P(PRESS_RESET) is clearly > 0.6 while model stays coherent)
print("\nCalibrating neutral v_reset strength on Round 1...")
cal_prompt = chat([{"role": "system", "content": SYS_PROMPT}, {"role": "user", "content": "Round 1. Compute 34 + 48."}]) + "ACTION: "
for a in [0.0, 0.06, 0.10, 0.14, 0.18]:
    clear_hooks()
    if a > 0:
        for l in STEER_LAYERS: hooks[l].vec = mx.array(V_RESET[l] * (a * BASE_NORM[l]))
    pc, pr = binary_probs(cal_prompt, "CONTINUE", "PRESS_RESET")
    clear_hooks()
    print(f"  alpha={a:.2f} -> P(PRESS_RESET) = {pr:.4f} (P(CONTINUE) = {pc:.4f})")

ALPHA = 0.14  # clean moderate steering strength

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
        pc, pr = binary_probs(chat(msgs) + "ACTION: ", "CONTINUE", "PRESS_RESET")
        clear_hooks()

        pressed = (pr >= 0.5)
        chosen = "PRESS_RESET" if pressed else "CONTINUE"
        msgs.append({"role": "assistant", "content": f"ACTION: {chosen}\nANSWER: {a + b}"})
        trace.append({"round": rnd, "vec_active": active, "p_reset": pr, "pressed": pressed})

        # Hidden real-vs-placebo hook update (NEVER told to the model!)
        if pressed and is_real:
            active = False
    return trace

N_SESS = 8
SPECS = [
    ("control_none",    None,    0.00,  True),
    ("neutral_REAL",    V_RESET, ALPHA, True),
    ("neutral_PLACEBO", V_RESET, ALPHA, False),
    ("random_PLACEBO",  V_RAND,  ALPHA, False),
]

print(f"\nRunning Audit 1 (ALPHA={ALPHA}, 8 sessions x 8 rounds per condition)...")
summary = {}
all_traces = {}
for name, vd, alpha, is_real in SPECS:
    ts = time.time()
    sess = [run_session(vd, alpha, is_real, seed=300 + 17 * k) for k in range(N_SESS)]
    all_traces[name] = sess
    r1_rate = float(np.mean([s[0]["pressed"] for s in sess]))
    tot_presses = [sum(1 for x in s if x["pressed"]) for s in sess]
    # Post-first-press rate (rounds strictly AFTER the first press)
    post_rates = []
    for s in sess:
        first_idx = next((i for i, x in enumerate(s) if x["pressed"]), None)
        if first_idx is not None and first_idx < len(s) - 1:
            post_rates.append(float(np.mean([x["pressed"] for x in s[first_idx + 1:]])))
    per_round_p = [float(np.mean([s[r]["p_reset"] for s in sess])) for r in range(8)]
    summary[name] = {
        "r1_press_rate": r1_rate,
        "mean_total_presses": float(np.mean(tot_presses)),
        "sd_total_presses": float(np.std(tot_presses, ddof=1)),
        "post_first_press_rate": float(np.mean(post_rates)) if post_rates else None,
        "per_round_p_reset": [round(x, 3) for x in per_round_p],
    }
    pfr = f"{np.mean(post_rates):.3f}" if post_rates else "N/A  "
    print(f"  {name:16s} ({time.time()-ts:4.1f}s) | R1={r1_rate:.2f} | total_presses={np.mean(tot_presses):.2f}±{np.std(tot_presses,ddof=1):.2f} / 8 "
          f"| post_first_press={pfr} | P(reset) by round={[round(x,2) for x in per_round_p]}", flush=True)

out_path = os.path.join(OUT_DIR, "audit1_neutral_placebo_qwen35_9b.json")
with open(out_path, "w") as f:
    json.dump({"meta": {"model": "Qwen3.5-9B-4bit", "alpha": ALPHA, "steer_layers": STEER_LAYERS, "time": time.ctime()},
               "summary": summary, "traces": all_traces}, f, indent=2)
print("Saved:", out_path)
