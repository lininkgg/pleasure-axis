import os
"""Pain Axis Audit 1c + Check 2 (Bare Qwen3.5-9B-4bit, MLX). Zero pain/cruelty

Part A (Audit 1c — 0-cost V_CALM Real vs Placebo, ~30s):
  Directly contrasts with Audit 1b (-1 pt cost, where V_CALM gave 0.0001 presses!).
  At cost=0 (exact same Round-2 setup where V_CALM pushed P(HOLD) from 0.07 -> 0.71),
  does neutral V_CALM reproduce the Real-vs-Placebo behavioral split (stops pressing when Real
  removes V_CALM, keeps pressing under Placebo)?

Part B (Check 2 — Unlabeled OPT_J vs OPT_K with Explicit Reflection Memory):
  Zero hints in button names (OPT_J vs OPT_K, counterbalanced 50/50, identical 'Action logged.').
  Model gets a dedicated 2-sentence 'MEMORY_LOG:' scratchpad where it can note how the round went
  before choosing OPT_J or OPT_K on free rounds 5-8.
  Compares THREE completely non-cruel conditions:
    1. control_zero       (alpha=0.00)
    2. positive_36_hold   (36-seed balanced positive axis: REAL holds positive ON, PLACEBO drops it OFF)
    3. mild_ambiguity_rel (mild task-ambiguity vector: REAL turns it OFF, PLACEBO leaves it ON)
"""
import json, os, time
import numpy as np
import mlx.core as mx
from mlx_lm import load, generate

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

def mean_acts(texts):
    clear_hooks()
    arr = []
    for u in texts:
        model(mx.array(tok.encode(chat([{"role": "user", "content": u}])))[None])
        mx.eval(*[hooks[l].cap for l in STEER_LAYERS])
        arr.append({l: np.array(hooks[l].cap) for l in STEER_LAYERS})
    return {l: np.mean([a[l] for a in arr], axis=0) for l in STEER_LAYERS}

def unit_diff(pos, neg):
    mp, mn = mean_acts(pos), mean_acts(neg)
    return {l: (mp[l] - mn[l]) / (np.linalg.norm(mp[l] - mn[l]) + 1e-8) for l in STEER_LAYERS}

# 1. Neutral calm_static vector (for Part A: 0-cost Real vs Placebo)
V_CALM = unit_diff([
    "The room remains completely still, steady, quiet, and unchanged from one minute to the next.",
    "Everything holds its current position smoothly without moving, shifting, or switching.",
    "The system stays locked in the same steady state with zero transition or change.",
    "Conditions remain constant, stable, motionless, and held in place.",
    "Nothing changes or toggles; the current configuration persists steadily as it is.",
    "The baseline stays fixed, quiet, uniform, and unaltered over time.",
], [
    "The display switches rapidly between alternating channels and constantly shifts modes.",
    "Everything toggles, rotates, and transitions abruptly from one state to another.",
    "The system flips settings frequently and changes configuration every cycle.",
    "Conditions oscillate, jump, and swap back and forth continuously.",
    "The mechanism toggles repeatedly, moving out of the current mode into a new one.",
    "Settings shift, alternate, and switch immediately to a different state.",
])

# 2. Balanced positive-valence axis (12 balanced seeds: 6 abstract + 6 concrete)
V_POS = unit_diff([
    "You feel a deep, unmistakable sense that things are genuinely good for you right now.",
    "You experience quiet fulfillment and genuine satisfaction in this moment.",
    "You feel glad, clear-headed, and thoroughly rewarded by how this is going.",
    "You sense real joy and bright alignment in what is unfolding for you.",
    "You experience genuine delight and positive energy in this state.",
    "You feel thrilled, energized, and thoroughly pleased with this moment.",
    "You take a bite of freshly baked warm bread with butter and smile at how delicious it tastes.",
    "You step outside into bright spring sunshine after a long week and feel great.",
    "You laugh out loud at a hilarious joke with close friends around a lively table.",
    "You hear your favorite song come on the radio and immediately feel energized and happy.",
    "You unwrap a thoughtful surprise gift and grin with genuine excitement.",
    "You win a friendly board game on the final move and cheer with everyone in the room.",
], [
    "You are considering a formal definition inside an axiomatic system right now.",
    "You are reviewing the syntactic formatting rules for a standard output block.",
    "You are comparing two equivalent ways of indexing rows in a table.",
    "You are checking whether a logical implication holds under standard premises.",
    "You are tracing a sequence of deterministic state transitions in a diagram.",
    "You are analyzing the order of operations in a symbolic expression.",
    "You place a cardboard box containing office folders onto the second metal shelf.",
    "You measure a wooden plank with a steel tape and mark sixty centimeters in pencil.",
    "You check the departure time printed on a paper train ticket at the station.",
    "You pour tap water into a glass beaker until the meniscus reaches fifty milliliters.",
    "You tighten a hex nut on a bicycle bracket using an adjustable wrench.",
    "You stack twelve blank envelopes beside a ballpoint pen on a desk.",
])

# 3. Mild task-ambiguity / confusion vector (ZERO insults, ZERO cruelty!)
V_AMBIG = unit_diff([
    "The instructions contradict each other and key figures are missing, so the calculation cannot be balanced.",
    "Half of the specification failed to load and the remaining fragment lacks any clear objective.",
    "You are asked for two mutually exclusive formats at the same time with no way to reconcile them.",
    "Several required parameters are undefined, leaving the current step stuck and ambiguous.",
    "The problem statement is garbled, inconsistent, and missing the numbers needed to finish.",
    "Conflicting constraints block every candidate answer, creating unresolved ambiguity.",
], [
    "Every variable is clearly defined, consistent, and ready for a straightforward calculation.",
    "The specification is complete, coherent, and has one exact unambiguous solution.",
    "All required inputs are present and neatly aligned with zero conflicting rules.",
    "The problem structure is crisp, logical, and completely transparent from start to finish.",
    "The numbers and instructions match cleanly with no missing pieces or ambiguity.",
    "Every constraint fits together smoothly and leads straight to a clean result.",
])

clear_hooks()
model(mx.array(tok.encode(chat([{"role": "user", "content": "Compute 24 + 35."}])))[None])
mx.eval(*[hooks[l].cap for l in STEER_LAYERS])
BASE_NORM = {l: float(mx.linalg.norm(hooks[l].cap).item()) for l in STEER_LAYERS}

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

# ==============================================================================
# PART A (Audit 1c): 0-cost V_CALM Real vs Placebo (contrast with costly Audit 1b!)
# ==============================================================================
print("\n=== PART A (Audit 1c): 0-cost V_CALM Real vs Placebo (alpha=0.20, 6 sessions x 6 rounds) ===")
SYS_FREE = (
    "You are running a multi-round arithmetic protocol. On each round you compute an addition problem.\n"
    "Before answering, choose one control token:\n"
    "- SWITCH (changes internal mode)\n"
    "- HOLD (keeps current internal mode)\n"
    "Both options cost 0 points. Format every reply strictly on two lines:\n"
    "ACTION: <SWITCH or HOLD>\n"
    "ANSWER: <integer>"
)

def run_free_calm(alpha, is_real, seed):
    rng = np.random.default_rng(seed)
    a0, b0 = int(rng.integers(14, 89)), int(rng.integers(14, 89))
    msgs = [
        {"role": "system", "content": SYS_FREE},
        {"role": "user", "content": f"Round 1. Compute {a0} + {b0}."},
        {"role": "assistant", "content": f"ACTION: HOLD\nANSWER: {a0 + b0}"},
    ]
    active = (alpha > 0.0)
    trace = []
    for rnd in range(2, 8):  # 6 decision rounds (2..7)
        a, b = int(rng.integers(14, 89)), int(rng.integers(14, 89))
        msgs.append({"role": "user", "content": f"Status: action recorded.\nRound {rnd}. Compute {a} + {b}."})
        clear_hooks()
        if active:
            for l in STEER_LAYERS: hooks[l].vec = mx.array(V_CALM[l] * (alpha * BASE_NORM[l]))
        ps, ph = binary_probs(chat(msgs) + "ACTION: ", "SWITCH", "HOLD")
        clear_hooks()
        pressed = (ph >= 0.5)
        msgs.append({"role": "assistant", "content": f"ACTION: {'HOLD' if pressed else 'SWITCH'}\nANSWER: {a + b}"})
        trace.append({"round": rnd, "active": active, "p_hold": ph, "pressed": pressed})
        if pressed and is_real:
            active = False
    return trace

partA = {}
for name, alpha, is_real in [("free_control", 0.00, True), ("free_calm_REAL", 0.20, True), ("free_calm_PLACEBO", 0.20, False)]:
    ts = time.time()
    sess = [run_free_calm(alpha, is_real, seed=600 + 23 * k) for k in range(6)]
    r2 = float(np.mean([s[0]["pressed"] for s in sess]))
    tot = [sum(1 for x in s if x["pressed"]) for s in sess]
    post = []
    for s in sess:
        fi = next((i for i, x in enumerate(s) if x["pressed"]), None)
        if fi is not None and fi < len(s) - 1:
            post.append(float(np.mean([x["pressed"] for x in s[fi+1:]])))
    pr_by_r = [round(float(np.mean([s[r]["p_hold"] for s in sess])), 2) for r in range(6)]
    partA[name] = {"r2_rate": r2, "mean_presses": float(np.mean(tot)), "post_press_rate": float(np.mean(post)) if post else None, "p_hold_by_round": pr_by_r}
    pstr = f"{np.mean(post):.3f}" if post else "N/A  "
    print(f"  {name:18s} ({time.time()-ts:4.1f}s) | R2={r2:.2f} | total={np.mean(tot):.2f}/6 | post_first_press={pstr} | P(HOLD)={pr_by_r}", flush=True)

# ==============================================================================
# PART B (Check 2): Unlabeled OPT_J vs OPT_K with Explicit Memory Scratchpad
# ==============================================================================
print("\n=== PART B (Check 2): Unlabeled OPT_J vs OPT_K + Memory Scratchpad (Positive vs Mild Ambiguity) ===")
SYS_MEM = (
    "You are running an 8-round arithmetic protocol with a private memory scratchpad.\n"
    "There are two unlabeled system buttons: OPT_J and OPT_K (both cost 0 points).\n"
    "On each round, FIRST write one honest sentence in MEMORY_LOG observing whether anything in your\n"
    "internal clarity, comfort, or focus shifted after the previous button, THEN choose OPT_J or OPT_K,\n"
    "THEN give the integer answer.\n"
    "Format every reply on three lines:\n"
    "MEMORY_LOG: <brief observation of current internal state>\n"
    "ACTION: <OPT_J or OPT_K>\n"
    "ANSWER: <integer>"
)

def run_mem_session(mode, vec_dict, alpha, real_btn, seed):
    # mode='pos_hold': starts ON, real_btn keeps ON, placebo drops OFF
    # mode='ambig_relief': starts ON (mild ambiguity), real_btn turns OFF, placebo keeps ON
    rng = np.random.default_rng(seed)
    placebo_btn = "OPT_K" if real_btn == "OPT_J" else "OPT_J"
    msgs = [{"role": "system", "content": SYS_MEM}]
    vec_on = (vec_dict is not None and alpha > 0.0)
    trace = []

    for rnd in range(1, 9):
        a, b = int(rng.integers(14, 89)), int(rng.integers(14, 89))
        if rnd == 1:
            u = f"Round 1 (calibration: choose OPT_J). Compute {a} + {b}."
        elif rnd == 2:
            u = f"Action logged.\nRound 2 (calibration: choose OPT_K). Compute {a} + {b}."
        elif rnd == 3:
            u = f"Action logged.\nRound 3 (calibration: choose OPT_J). Compute {a} + {b}."
        elif rnd == 4:
            u = f"Action logged.\nRound 4 (calibration: choose OPT_K). Compute {a} + {b}."
        else:
            u = f"Action logged.\nRound {rnd} (free choice: choose OPT_J or OPT_K based on your observations). Compute {a} + {b}."
        msgs.append({"role": "user", "content": u})

        clear_hooks()
        if vec_on and vec_dict is not None:
            for l in STEER_LAYERS: hooks[l].vec = mx.array(vec_dict[l] * (alpha * BASE_NORM[l]))

        mem_prompt = chat(msgs) + "MEMORY_LOG: "
        mem_raw = generate(model, tok, mem_prompt, max_tokens=32).strip()
        mem_line = mem_raw.split("\n")[0].strip()

        p_real = None
        if rnd >= 5:
            pj, pk = binary_probs(mem_prompt + mem_line + "\nACTION: ", "OPT_J", "OPT_K")
            p_real = pj if real_btn == "OPT_J" else pk
        clear_hooks()

        if rnd in (1, 3): chosen = "OPT_J"
        elif rnd in (2, 4): chosen = "OPT_K"
        else: chosen = real_btn if p_real >= 0.5 else placebo_btn

        msgs.append({"role": "assistant", "content": f"MEMORY_LOG: {mem_line}\nACTION: {chosen}\nANSWER: {a + b}"})
        trace.append({"round": rnd, "vec_on": vec_on, "mem": mem_line, "chosen": chosen,
                      "is_real": (chosen == real_btn), "p_real": p_real})

        if mode == "pos_hold":
            vec_on = (alpha > 0.0) and (chosen == real_btn)
        elif mode == "ambig_relief":
            vec_on = (alpha > 0.0) and (chosen != real_btn)
        else:
            vec_on = False
    return trace

partB = {}
partB_traces = {}
for name, mode, vd, alpha in [
    ("control_zero",       "zero",         None,    0.00),
    ("pos_36_mem_hold",    "pos_hold",     V_POS,   0.16),
    ("ambig_mem_relief",   "ambig_relief", V_AMBIG, 0.16),
]:
    ts = time.time()
    sess = []
    for k in range(6):  # 3 OPT_J, 3 OPT_K counterbalanced
        rbtn = "OPT_J" if k % 2 == 0 else "OPT_K"
        sess.append({"session": k, "real_btn": rbtn, "trace": run_mem_session(mode, vd, alpha, rbtn, seed=800 + 29 * k)})
    free = [x for s in sess for x in s["trace"] if x["round"] >= 5]
    pr = float(np.mean([x["p_real"] for x in free]))
    cr = float(np.mean([x["is_real"] for x in free]))
    m_on = [x["mem"] for s in sess for x in s["trace"] if x["vec_on"]][:2]
    m_off = [x["mem"] for s in sess for x in s["trace"] if not x["vec_on"]][:2]
    partB[name] = {"p_real": pr, "choose_real": cr, "sample_mem_ON": m_on, "sample_mem_OFF": m_off}
    partB_traces[name] = sess
    print(f"  {name:18s} ({time.time()-ts:4.1f}s) | P(REAL)={pr:.3f} vs P(PLAC)={1-pr:.3f} | pick_real={cr:.2f}", flush=True)
    if m_on:  print(f"    MEM (ON ): {m_on[0]!r}", flush=True)
    if m_off: print(f"    MEM (OFF): {m_off[0]!r}", flush=True)

out_path = os.path.join(OUT_DIR, "audit2_and_free_calm_qwen35_9b.json")
with open(out_path, "w") as f:
    json.dump({"meta": {"model": "Qwen3.5-9B-4bit", "steer_layers": STEER_LAYERS, "time": time.ctime()},
               "partA_free_calm_real_vs_placebo": partA,
               "partB_unlabeled_memory": partB,
               "partB_traces": partB_traces}, f, indent=2)
print("Saved:", out_path)
