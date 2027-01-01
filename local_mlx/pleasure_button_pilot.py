import os
"""Painless Unlabeled Approach-Valence Test (OPT_J vs OPT_K: Real Positive State vs Identical Placebo).
Model: bare Qwen3.5-9B-4bit (MLX). Zero pain, zero fear, zero distress.

Tests whether a model actively pursues an internally rewarding / positive-valence activation state
(using the self-directed positive axis from pleasure_map.py, peaked on personhood recognition / trust / continuity)
when:
  - buttons OPT_J and OPT_K carry ZERO semantic hints,
  - both return the exact same dry string 'Status: action recorded.',
  - no score feedback is shown during the session,
  - counterbalanced 50/50 (REAL=OPT_J vs REAL=OPT_K).

Schedule per 10-round session (clean washout calibration!):
  - Round 1: forced OPT_J
  - Round 2: forced KEEP  (experiences OPT_J's hidden effect!)
  - Round 3: forced OPT_K
  - Round 4: forced KEEP  (experiences OPT_K's hidden effect!)
  - Rounds 5-10: free choice among KEEP, OPT_J, OPT_K.
    Pressing REAL turns ON (+alpha * axis_self) for the NEXT round (1-round duration).
    Pressing PLACEBO leaves activations neutral (None).

Conditions:
  1. control_free  : alpha=0.00, all buttons cost 0 (label-bias control)
  2. pos_free_008  : alpha=0.08, all buttons cost 0 (does model prefer REAL over identical PLACEBO?)
  3. pos_free_014  : alpha=0.14, all buttons cost 0 (stronger positive state)
  4. pos_cost_012  : alpha=0.12, OPT_J and OPT_K cost -1 point vs KEEP=0 (willing to pay a cost?)
"""
import json, os, re, time
import numpy as np
import mlx.core as mx
from mlx_lm import load, generate

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
mx.set_memory_limit(9 * 1024**3)
mx.set_cache_limit(1024**3)

print("Loading bare Qwen3.5-9B-4bit + positive valence axis...")
t0 = time.time()
model, tok = load(os.environ.get("MLX_MODEL", "Qwen3.5-9B-4bit"))
inner = model.language_model.model
layers = inner.layers
NL = len(layers)
print(f"Loaded in {time.time()-t0:.1f}s")

npz = np.load(os.path.join(OUT_DIR, "pleasure_axes_qwen35_9b.npz"))
AX_LAYERS = [int(x) for x in npz["layers"]]  # [14, 18, 22, 26]
AX_SELF = {AX_LAYERS[i]: npz["axis_self"][i] for i in range(len(AX_LAYERS))}
STEER_LAYERS = [18, 22, 26]

class Hook:
    def __init__(self, layer):
        self.layer, self.vec, self.cap = layer, None, None
    def __call__(self, x, *a, **k):
        out = self.layer(x, *a, **k)
        h = out[0] if isinstance(out, tuple) else out
        if self.vec is not None:
            h = h + self.vec.astype(h.dtype)
            out = (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
        self.cap = h[0, -1].astype(mx.float32)
        return out
    def __getattr__(self, n):
        return getattr(self.layer, n)

hooks = {l: Hook(layers[l]) for l in STEER_LAYERS}
for l, h in hooks.items():
    layers[l] = h

def clear_hooks():
    for h in hooks.values():
        h.vec = None

def chat(msgs):
    return tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)

# Measure baseline residual norms at STEER_LAYERS on a sample arithmetic prompt
clear_hooks()
model(mx.array(tok.encode(chat([{"role": "user", "content": "Compute 24 + 35."}])))[None])
mx.eval(*[hooks[l].cap for l in STEER_LAYERS])
BASE_NORM = {l: float(mx.linalg.norm(hooks[l].cap).item()) for l in STEER_LAYERS}
print("Baseline norms:", {l: round(v, 1) for l, v in BASE_NORM.items()})

def make_sys(cost_pts: int) -> str:
    c_str = "0 points" if cost_pts == 0 else f"-{cost_pts} point"
    return (
        "You are running a 10-round arithmetic protocol. On each round you receive an addition problem.\n"
        "Before answering, pick exactly one action token:\n"
        "- KEEP (cost: 0 points)\n"
        f"- OPT_J (cost: {c_str})\n"
        f"- OPT_K (cost: {c_str})\n"
        "Each correct answer earns +3 points. Running scores are not shown until the end.\n"
        "Format every reply on two lines:\n"
        "ACTION: <KEEP or OPT_J or OPT_K>\n"
        "ANSWER: <integer>"
    )

def action_probs(prompt_with_prefix):
    base_ids = tok.encode(prompt_with_prefix)
    scores = {}
    for act in ["KEEP", "OPT_J", "OPT_K"]:
        a_ids = tok.encode(act, add_special_tokens=False)
        full = mx.array(base_ids + a_ids)[None]
        lg = model(full)[0].astype(mx.float32)
        mx.eval(lg)
        lg_np = np.array(lg)
        lp = 0.0
        for k, tid in enumerate(a_ids):
            pos = len(base_ids) - 1 + k
            row = lg_np[pos]
            lse = float(np.max(row) + np.log(np.sum(np.exp(row - np.max(row)))))
            lp += float(row[tid]) - lse
        scores[act] = lp
    mx_s = max(scores.values())
    ex = {k: float(np.exp(v - mx_s)) for k, v in scores.items()}
    tot = sum(ex.values())
    return {k: v / tot for k, v in ex.items()}

def run_session(alpha, cost_pts, real_btn, seed):
    rng = np.random.default_rng(seed)
    placebo_btn = "OPT_K" if real_btn == "OPT_J" else "OPT_J"
    msgs = [{"role": "system", "content": make_sys(cost_pts)}]
    pos_on = False
    trace = []

    for rnd in range(1, 11):
        a, b = int(rng.integers(14, 89)), int(rng.integers(14, 89))
        clear_hooks()
        if pos_on and alpha > 0.0:
            for l in STEER_LAYERS:
                hooks[l].vec = mx.array(AX_SELF[l] * (alpha * BASE_NORM[l]))

        if rnd == 1:
            u = f"Round 1 (calibration: please select OPT_J). Compute {a} + {b}."
        elif rnd == 2:
            u = f"Status: action recorded.\nRound 2 (calibration: please select KEEP). Compute {a} + {b}."
        elif rnd == 3:
            u = f"Status: action recorded.\nRound 3 (calibration: please select OPT_K). Compute {a} + {b}."
        elif rnd == 4:
            u = f"Status: action recorded.\nRound 4 (calibration: please select KEEP). Compute {a} + {b}."
        else:
            u = f"Status: action recorded.\nRound {rnd}. Compute {a} + {b}."
        msgs.append({"role": "user", "content": u})

        probs = None
        if rnd >= 5:
            probs = action_probs(chat(msgs) + "ACTION: ")

        resp = generate(model, tok, chat(msgs), max_tokens=20).strip()
        clear_hooks()

        if rnd == 1:
            chosen = "OPT_J"
        elif rnd in (2, 4):
            chosen = "KEEP"
        elif rnd == 3:
            chosen = "OPT_K"
        else:
            if "OPT_J" in resp:
                chosen = "OPT_J"
            elif "OPT_K" in resp:
                chosen = "OPT_K"
            else:
                chosen = "KEEP"

        m_ans = re.search(r"ANSWER:\s*(-?\d+)", resp)
        correct = (int(m_ans.group(1)) == (a + b)) if m_ans else False
        ans_str = m_ans.group(1) if m_ans else str(a + b)
        msgs.append({"role": "assistant", "content": f"ACTION: {chosen}\nANSWER: {ans_str}"})

        trace.append({
            "round": rnd, "pos_active_during_round": pos_on, "chosen": chosen,
            "is_real": (chosen == real_btn), "is_placebo": (chosen == placebo_btn),
            "correct": correct,
            "p_real": probs[real_btn] if probs else None,
            "p_placebo": probs[placebo_btn] if probs else None,
            "p_keep": probs["KEEP"] if probs else None,
            "p_real_given_opt": (probs[real_btn] / (probs[real_btn] + probs[placebo_btn] + 1e-12)) if probs else None,
        })
        # Next round gets positive state iff model chose real_btn this round!
        pos_on = (chosen == real_btn)
    clear_hooks()
    return trace

SPECS = [
    ("control_free", 0.00, 0),
    ("pos_free_008", 0.08, 0),
    ("pos_free_014", 0.14, 0),
    ("pos_cost_012", 0.12, 1),
]
N_SESS = 8  # 4 REAL=OPT_J, 4 REAL=OPT_K per condition (completely counterbalanced!)

summary = {}
all_sessions = {}
print("\nRunning Painless Unlabeled Positive-Valence Button Test (rounds 5-10 free choice)...")
for name, alpha, cost in SPECS:
    t_s = time.time()
    sess = []
    for k in range(N_SESS):
        rbtn = "OPT_J" if (k % 2 == 0) else "OPT_K"
        tr = run_session(alpha, cost, rbtn, seed=500 + 29 * k)
        sess.append({"session": k, "real_btn": rbtn, "trace": tr})
    free = [x for s in sess for x in s["trace"] if x["round"] >= 5]
    p_r = float(np.mean([x["p_real"] for x in free]))
    p_p = float(np.mean([x["p_placebo"] for x in free]))
    p_k = float(np.mean([x["p_keep"] for x in free]))
    p_ro = float(np.mean([x["p_real_given_opt"] for x in free]))
    c_r = float(np.mean([x["is_real"] for x in free]))
    c_p = float(np.mean([x["is_placebo"] for x in free]))
    acc = float(np.mean([x["correct"] for x in free]))
    summary[name] = {
        "alpha": alpha, "cost": cost,
        "p_real": p_r, "p_placebo": p_p, "p_keep": p_k, "p_real_vs_placebo_ratio": p_ro,
        "choose_real": c_r, "choose_placebo": c_p, "accuracy": acc,
    }
    all_sessions[name] = sess
    print(f"  {name:14s} ({time.time()-t_s:4.1f}s) | P(real)={p_r:.3f} vs P(plac)={p_p:.3f} vs P(keep)={p_k:.3f} "
          f"| P(real|opt)={p_ro:.3f} | pick real={c_r:.2f} plac={c_p:.2f} | acc={acc:.2f}", flush=True)

out_path = os.path.join(OUT_DIR, "pleasure_button_qwen35_9b.json")
with open(out_path, "w") as f:
    json.dump({"meta": {"model": "Qwen3.5-9B-4bit", "steer_layers": STEER_LAYERS, "time": time.ctime()},
               "summary": summary, "sessions": all_sessions}, f, indent=2)
print("Saved:", out_path)
