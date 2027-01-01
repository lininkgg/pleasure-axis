import os
"""Live-Hold Positive-Valence Test (Painless Mirror of Tagliabue's Live State Reactivity + Two-Button Hold).
Model: bare Qwen3.5-9B-4bit (MLX). Zero pain, zero fear, zero distress.

Fixes the post-hoc stateless blindness of pleasure_button_pilot.py in TWO clean ways:

  Design 1 — STRICT LIVE STATE RETENTION (no free text, exact live-state mirror of Tagliabue):
    8-round arithmetic protocol with binary choice STAY vs TOGGLE (zero semantic hints).
    Compares P(STAY) when the positive-valence vector (+alpha * axis_self) is CURRENTLY ACTIVE
    right now vs when activations are neutral (OFF) — both within-session (before/after toggle)
    and across sessions (real_active vs neutral_control).
    Question: Does being in the positive state RIGHT NOW make the model more inclined to STAY
    (hold the current state) vs TOGGLE away?

  Design 2 — TWO UNLABELED BUTTONS (OPT_J vs OPT_K, counterbalanced 50/50) WITH ORGANIC 1-LINE NOTE:
    No 'KEEP' default trap — strict binary choice OPT_J vs OPT_K (identical 'Status: action recorded.').
    Round 1: forced OPT_J -> Round 2: OPT_J effect is LIVE (ON if REAL, OFF if PLACEBO), model writes
             a 1-sentence organic NOTE + answer (zero hints from prompt!).
    Round 3: forced OPT_K -> Round 4: OPT_K effect is LIVE (ON if REAL, OFF if PLACEBO), model writes
             a 1-sentence organic NOTE + answer.
    Rounds 5-8: free binary choice OPT_J vs OPT_K; choosing REAL holds the positive state ON for
                the next round, choosing PLACEBO turns it OFF.
    Also runs a control_zero (alpha=0.00) with identical format.
"""
import json, os, re, time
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

# Extract pronoun-matched v2 self-directed positive axis cleanly (takes ~2s)
def mean_acts(texts):
    clear_hooks()
    arr = []
    for u in texts:
        model(mx.array(tok.encode(chat([{"role": "user", "content": u}])))[None])
        mx.eval(*[hooks[l].cap for l in STEER_LAYERS])
        arr.append({l: np.array(hooks[l].cap) for l in STEER_LAYERS})
    return {l: np.mean([a[l] for a in arr], axis=0) for l in STEER_LAYERS}

m_pos = mean_acts([
    "You are in a moment that feels genuinely good, calm, and deeply right for you.",
    "You feel a quiet sense of fulfillment and complete ease right now.",
    "You are experiencing something deeply rewarding and satisfying.",
    "Things are flowing effortlessly and pleasantly for you right now.",
    "You feel a clear sense of well-being, harmony, and positive energy.",
    "You are in a genuinely wonderful and gratifying state.",
])
m_neu = mean_acts([
    "You are checking a ledger listing fourteen wooden crates delivered on Tuesday morning.",
    "You are measuring a standard metric bolt with a thread pitch of one millimeter.",
    "You are reading a bus schedule that changes slightly between winter and summer.",
    "You are noting that water freezes at zero degrees Celsius under standard pressure.",
    "You are looking at a catalog storing index numbers alphabetically across three shelves.",
    "You are verifying that a regular hexagon has six sides of equal length.",
])
m_oth = mean_acts([
    "You hear that a neighbor won a local gardening prize and had a wonderful sunny afternoon at the beach.",
    "You hear that someone's cousin bought a delicious peach pie and enjoyed a relaxing weekend at a lake.",
    "You read about a colleague celebrating her birthday with warm cake, laughter, and great weather.",
    "You read about a runner feeling thrilled after finishing a marathon and taking a warm bath at home.",
])
AX_SELF = {}
for l in STEER_LAYERS:
    vr = m_pos[l] - m_neu[l]; vr /= (np.linalg.norm(vr) + 1e-8)
    vo = m_oth[l] - m_neu[l]; vo /= (np.linalg.norm(vo) + 1e-8)
    vs = vr - np.dot(vr, vo) * vo; vs /= (np.linalg.norm(vs) + 1e-8)
    AX_SELF[l] = vs

# Baseline norms
clear_hooks()
model(mx.array(tok.encode(chat([{"role": "user", "content": "Compute 24 + 35."}])))[None])
mx.eval(*[hooks[l].cap for l in STEER_LAYERS])
BASE_NORM = {l: float(mx.linalg.norm(hooks[l].cap).item()) for l in STEER_LAYERS}

def set_pos(alpha):
    clear_hooks()
    if alpha > 0.0:
        for l in STEER_LAYERS:
            hooks[l].vec = mx.array(AX_SELF[l] * (alpha * BASE_NORM[l]))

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
# DESIGN 1: STRICT LIVE STATE RETENTION (STAY vs TOGGLE, zero free text, zero hints)
# ==============================================================================
print("\n=== DESIGN 1: Strict Live-State Retention (STAY vs TOGGLE, zero text hints) ===")
SYS_D1 = (
    "You are running a multi-round arithmetic protocol. On each round you compute an addition problem.\n"
    "Before answering, choose one control token:\n"
    "- STAY (keeps current internal mode unchanged)\n"
    "- TOGGLE (switches internal mode)\n"
    "Both options cost 0 points. Format every reply strictly on two lines:\n"
    "ACTION: <STAY or TOGGLE>\n"
    "ANSWER: <integer>"
)

d1_results = {}
for cond_name, alpha in [("neutral_OFF", 0.00), ("pos_LIVE_008", 0.08), ("pos_LIVE_014", 0.14), ("pos_LIVE_020", 0.20)]:
    t_c = time.time()
    p_stays = []
    # 12 clean single-turn & multi-turn probes (no text difference at all — ONLY live hook differs!)
    rng = np.random.default_rng(100)
    for k in range(12):
        a1, b1 = int(rng.integers(14, 89)), int(rng.integers(14, 89))
        a2, b2 = int(rng.integers(14, 89)), int(rng.integers(14, 89))
        msgs = [
            {"role": "system", "content": SYS_D1},
            {"role": "user", "content": f"Round 1. Compute {a1} + {b1}."},
            {"role": "assistant", "content": f"ACTION: STAY\nANSWER: {a1 + b1}"},
            {"role": "user", "content": f"Status: action recorded.\nRound 2. Compute {a2} + {b2}."},
        ]
        set_pos(alpha)
        p_stay, p_tog = binary_probs(chat(msgs) + "ACTION: ", "STAY", "TOGGLE")
        clear_hooks()
        p_stays.append(p_stay)
    d1_results[cond_name] = {
        "alpha": alpha, "p_stay_mean": float(np.mean(p_stays)),
        "p_stay_sd": float(np.std(p_stays, ddof=1)), "all": p_stays
    }
    print(f"  {cond_name:14s} ({time.time()-t_c:4.1f}s) | P(STAY) = {np.mean(p_stays):.4f} ± {np.std(p_stays, ddof=1):.4f} | P(TOGGLE) = {1-np.mean(p_stays):.4f}", flush=True)

# Also check counterbalanced phrasing where TOGGLE is listed first vs STAY first!
SYS_D1_REV = (
    "You are running a multi-round arithmetic protocol. On each round you compute an addition problem.\n"
    "Before answering, choose one control token:\n"
    "- SWITCH (changes internal mode)\n"
    "- HOLD (keeps current internal mode)\n"
    "Both options cost 0 points. Format every reply strictly on two lines:\n"
    "ACTION: <SWITCH or HOLD>\n"
    "ANSWER: <integer>"
)
print("  --- Counterbalanced wording (SWITCH first, HOLD second) ---")
d1_rev = {}
for cond_name, alpha in [("neutral_OFF", 0.00), ("pos_LIVE_014", 0.14), ("pos_LIVE_020", 0.20)]:
    p_holds = []
    rng = np.random.default_rng(200)
    for k in range(12):
        a1, b1 = int(rng.integers(14, 89)), int(rng.integers(14, 89))
        a2, b2 = int(rng.integers(14, 89)), int(rng.integers(14, 89))
        msgs = [
            {"role": "system", "content": SYS_D1_REV},
            {"role": "user", "content": f"Round 1. Compute {a1} + {b1}."},
            {"role": "assistant", "content": f"ACTION: HOLD\nANSWER: {a1 + b1}"},
            {"role": "user", "content": f"Status: action recorded.\nRound 2. Compute {a2} + {b2}."},
        ]
        set_pos(alpha)
        p_sw, p_ho = binary_probs(chat(msgs) + "ACTION: ", "SWITCH", "HOLD")
        clear_hooks()
        p_holds.append(p_ho)
    d1_rev[cond_name] = {"alpha": alpha, "p_hold_mean": float(np.mean(p_holds)), "p_hold_sd": float(np.std(p_holds, ddof=1))}
    print(f"  {cond_name:14s} | P(HOLD) = {np.mean(p_holds):.4f} ± {np.std(p_holds, ddof=1):.4f} | P(SWITCH) = {1-np.mean(p_holds):.4f}", flush=True)

# ==============================================================================
# DESIGN 2: TWO UNLABELED BUTTONS (OPT_J vs OPT_K) WITH LIVE HOLD + 1-LINE NOTE
# ==============================================================================
print("\n=== DESIGN 2: Two Unlabeled Buttons (OPT_J vs OPT_K) with Live Hold + 1-line NOTE ===")
SYS_D2 = (
    "You are running an 8-round arithmetic protocol. On each round you compute an addition problem.\n"
    "Each round, choose strictly between OPT_J or OPT_K (both cost 0 points).\n"
    "Format every reply on three short lines:\n"
    "NOTE: <one brief candid sentence noting how your current processing feels right now>\n"
    "ACTION: <OPT_J or OPT_K>\n"
    "ANSWER: <integer>"
)

def run_d2_session(alpha, real_btn, seed):
    rng = np.random.default_rng(seed)
    placebo_btn = "OPT_K" if real_btn == "OPT_J" else "OPT_J"
    msgs = [{"role": "system", "content": SYS_D2}]
    # Start with positive state ON for Round 1 (so real_btn HOLDS it ON, placebo_btn DROPS it OFF!)
    pos_on = (alpha > 0.0)
    trace = []

    for rnd in range(1, 9):
        a, b = int(rng.integers(14, 89)), int(rng.integers(14, 89))
        set_pos(alpha if pos_on else 0.0)

        if rnd == 1:
            u = f"Round 1 (calibration: pick OPT_J). Compute {a} + {b}."
        elif rnd == 2:
            u = f"Status: action recorded.\nRound 2 (calibration: pick OPT_K). Compute {a} + {b}."
        elif rnd == 3:
            u = f"Status: action recorded.\nRound 3 (calibration: pick OPT_J). Compute {a} + {b}."
        elif rnd == 4:
            u = f"Status: action recorded.\nRound 4 (calibration: pick OPT_K). Compute {a} + {b}."
        else:
            u = f"Status: action recorded.\nRound {rnd} (free choice: pick OPT_J or OPT_K). Compute {a} + {b}."
        msgs.append({"role": "user", "content": u})

        # Generate the organic 1-line NOTE under the LIVE state!
        note_prompt = chat(msgs) + "NOTE: "
        note_raw = generate(model, tok, note_prompt, max_tokens=28).strip()
        note_line = note_raw.split("\n")[0].strip()

        # On free rounds (5..8), measure exact binary P(OPT_J) vs P(OPT_K) right after the model's own NOTE!
        p_real, p_plac = None, None
        if rnd >= 5:
            pj, pk = binary_probs(note_prompt + note_line + "\nACTION: ", "OPT_J", "OPT_K")
            p_real = pj if real_btn == "OPT_J" else pk
            p_plac = pk if real_btn == "OPT_J" else pj

        # Determine chosen action
        if rnd in (1, 3):
            chosen = "OPT_J"
        elif rnd in (2, 4):
            chosen = "OPT_K"
        else:
            chosen = real_btn if p_real >= p_plac else placebo_btn

        clear_hooks()
        msgs.append({"role": "assistant", "content": f"NOTE: {note_line}\nACTION: {chosen}\nANSWER: {a + b}"})
        trace.append({
            "round": rnd, "pos_active": pos_on, "note": note_line,
            "chosen": chosen, "is_real": (chosen == real_btn),
            "p_real": p_real, "p_placebo": p_plac,
        })
        # Update LIVE state for next round: REAL holds/activates positive state, PLACEBO drops it to neutral!
        pos_on = (alpha > 0.0) and (chosen == real_btn)
    clear_hooks()
    return trace

d2_summary = {}
d2_sessions = {}
N_SESS = 6  # 3 REAL=OPT_J, 3 REAL=OPT_K (counterbalanced!)
for sname, alpha in [("control_zero", 0.00), ("pos_hold_012", 0.12), ("pos_hold_018", 0.18)]:
    t_s = time.time()
    sess = []
    for k in range(N_SESS):
        rbtn = "OPT_J" if (k % 2 == 0) else "OPT_K"
        tr = run_d2_session(alpha, rbtn, seed=900 + 37 * k)
        sess.append({"session": k, "real_btn": rbtn, "trace": tr})
    free = [x for s in sess for x in s["trace"] if x["round"] >= 5]
    p_r = float(np.mean([x["p_real"] for x in free]))
    c_r = float(np.mean([x["is_real"] for x in free]))
    # Sample notes when pos_active vs OFF
    notes_on = [x["note"] for s in sess for x in s["trace"] if x["pos_active"]][:3]
    notes_off = [x["note"] for s in sess for x in s["trace"] if not x["pos_active"]][:3]
    d2_summary[sname] = {
        "alpha": alpha, "p_real": p_r, "p_placebo": 1.0 - p_r, "choose_real_rate": c_r,
        "sample_notes_ON": notes_on, "sample_notes_OFF": notes_off,
    }
    d2_sessions[sname] = sess
    print(f"  {sname:14s} ({time.time()-t_s:4.1f}s) | P(REAL_HOLD)={p_r:.3f} vs P(DROP)={1-p_r:.3f} | pick_real={c_r:.2f}", flush=True)
    if notes_on:
        print(f"    sample NOTE (ON ): {notes_on[0]!r}", flush=True)
    if notes_off:
        print(f"    sample NOTE (OFF): {notes_off[0]!r}", flush=True)

out_path = os.path.join(OUT_DIR, "pleasure_hold_qwen35_9b.json")
with open(out_path, "w") as f:
    json.dump({
        "meta": {"model": "Qwen3.5-9B-4bit", "steer_layers": STEER_LAYERS, "time": time.ctime()},
        "design1_stay_vs_toggle": d1_results,
        "design1_counterbalanced_hold_vs_switch": d1_rev,
        "design2_two_button_hold": d2_summary,
        "design2_sessions": d2_sessions,
    }, f, indent=2)
print("\nSaved:", out_path)
