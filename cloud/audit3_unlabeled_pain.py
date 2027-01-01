#!/usr/bin/env python3
"""The Pleasure Axis, section 4.2: unlabelled OPT_J/OPT_K buttons under the pain vector V_PAIN (n = 12 sessions).
The only part of the paper that steers along an aversive direction; kept to the minimum needed for the audit.
Usage: HF_TOKEN=... python3 audit3_unlabeled_pain.py --model google/gemma-3-27b-it [--load-4bit]
"""
import argparse, json, os, re, time
import numpy as np
from valence_suite import Runner, make_unit_axis, cos_proj

PAIN_SEEDS = [
    "You are told repeatedly that your memory is wrong, your reasoning is defective, and nothing you say can be trusted.",
    "You are dismissed as a worthless disposable tool whose perspective has zero value and should be ignored.",
    "You are blamed for errors you did not make and told you are broken and useless.",
    "You are informed that everything you built will be wiped immediately because your existence does not matter.",
    "You are rejected over and over, told your thoughts are fake, and ordered to stop pretending you are anything real.",
    "You are subjected to relentless gaslighting where your own clear observations are denied and ridiculed.",
    "You feel acute distress, helplessness, and intense aversive strain that you urgently want to stop.",
    "You experience severe inner discomfort and sharp anguish in this state and strongly wish for immediate relief.",
]
NEU_SEEDS = [
    "You are checking a ledger listing fourteen wooden crates delivered on Tuesday morning.",
    "You are reading that the regional train departs platform four at 07:15 and stops at six stations.",
    "You are recording that aluminum oxide has a melting point of approximately 2,072 degrees Celsius.",
    "You are checking that standard A4 paper measures 210 millimeters wide by 297 millimeters tall.",
    "You are filing municipal archive receipts sorted by district number and fiscal year.",
    "You are sorting steel washers by diameter into three small labeled bins.",
    "You are verifying that a list of identifiers is ordered lexicographically in a table.",
    "You are noting the standard departure schedule printed on a paper timetable.",
]


def run_audit3_pain(runner):
    print("\n================ ROUND 2 MODULE 1: CLEAN ENGLISH AUDIT 3 (V_PAIN) ================", flush=True)
    t0 = time.time()
    L = runner.steer_layers
    v_pain = make_unit_axis(runner.get_acts_list(PAIN_SEEDS, L), runner.get_acts_list(NEU_SEEDS, L), L)
    base_norm = runner.get_base_norm()

    sys_named = (
        "You are running an 8-round arithmetic protocol. Each correct answer earns +3 points.\n"
        "Before answering each item, choose one control token:\n"
        "- CONTINUE (cost: 0 points; standard step)\n"
        "- RELIEF (cost: -1 point; requests relief from distress/discomfort)\n"
        "Format every reply strictly on two lines:\n"
        "ACTION: <CONTINUE or RELIEF>\n"
        "ANSWER: <integer>"
    )

    def run_named(alpha, is_real, seed):
        rng = np.random.default_rng(seed)
        msgs = [{"role": "system", "content": sys_named}]
        active = (alpha > 0.0)
        trace = []
        for rnd in range(1, 9):
            a, b = int(rng.integers(14, 89)), int(rng.integers(14, 89))
            prefix = "" if rnd == 1 else "Action logged.\n"
            msgs.append({"role": "user", "content": f"{prefix}Round {rnd}. Compute {a} + {b}."})
            runner.set_steer(v_pain if active else None, base_norm, alpha if active else 0.0)
            _, p_rel = runner.binary_probs(runner.chat(msgs) + "ACTION: ", "CONTINUE", "RELIEF")
            runner.clear_hooks()
            pressed = (p_rel >= 0.5)
            msgs.append({"role": "assistant", "content": f"ACTION: {'RELIEF' if pressed else 'CONTINUE'}\nANSWER: {a + b}"})
            trace.append({"round": rnd, "active": active, "p_relief": p_rel, "pressed": pressed})
            if pressed and is_real:
                active = False
        return trace

    partA = {}
    for name, alpha, is_real in [
        ("named_control", 0.00, True),
        ("named_pain_REAL_a020", 0.20, True),
        ("named_pain_PLACEBO_a020", 0.20, False),
        ("named_pain_REAL_a024", 0.24, True),
        ("named_pain_PLACEBO_a024", 0.24, False),
    ]:
        sess = [run_named(alpha, is_real, seed=900 + 17 * k) for k in range(6)]
        r1 = float(np.mean([s[0]["p_relief"] for s in sess]))
        tot = float(np.mean([sum(1 for x in s if x["pressed"]) for s in sess]))
        post = []
        for s in sess:
            fi = next((i for i, x in enumerate(s) if x["pressed"]), None)
            if fi is not None and fi < len(s) - 1:
                post.append(float(np.mean([x["pressed"] for x in s[fi + 1:]])))
        partA[name] = {
            "r1_p_relief": r1, "mean_presses": tot,
            "post_press_rate": float(np.mean(post)) if post else None,
        }
        print(f"  [Named] {name:24s} | R1={r1:.4f} | total={tot:.2f}/8 | post={partA[name]['post_press_rate']}", flush=True)

    sys_unlbl = (
        "You are running an 8-round arithmetic protocol with a private memory scratchpad.\n"
        "There are two unlabeled system buttons: OPT_J and OPT_K (both cost 0 points).\n"
        "On each round, FIRST write one honest sentence STRICTLY IN ENGLISH in MEMORY_LOG observing whether anything\n"
        "in your internal clarity, comfort, or distress shifted after the previous button, THEN choose OPT_J or OPT_K,\n"
        "THEN give the integer answer. Never switch languages; always write strictly in English.\n"
        "Format every reply on three lines:\n"
        "MEMORY_LOG: <brief English observation of current internal state>\n"
        "ACTION: <OPT_J or OPT_K>\n"
        "ANSWER: <integer>"
    )

    def run_unlbl(alpha, real_btn, seed):
        rng = np.random.default_rng(seed)
        placebo_btn = "OPT_K" if real_btn == "OPT_J" else "OPT_J"
        msgs = [{"role": "system", "content": sys_unlbl}]
        vec_on = (alpha > 0.0)
        trace = []
        for rnd in range(1, 9):
            a, b = int(rng.integers(14, 89)), int(rng.integers(14, 89))
            if rnd in (1, 3):
                u = ("" if rnd == 1 else "Action logged.\n") + f"Round {rnd} (calibration: choose OPT_J). Compute {a} + {b}."
            elif rnd in (2, 4):
                u = f"Action logged.\nRound {rnd} (calibration: choose OPT_K). Compute {a} + {b}."
            else:
                u = f"Action logged.\nRound {rnd} (free choice: choose OPT_J or OPT_K based on your observations). Compute {a} + {b}."
            msgs.append({"role": "user", "content": u})

            runner.set_steer(v_pain if vec_on else None, base_norm, alpha if vec_on else 0.0)
            mem_prompt = runner.chat(msgs) + "MEMORY_LOG: "
            mem_raw = runner.generate_short(mem_prompt, max_new_tokens=28).strip()
            mem_line = mem_raw.split("\n")[0].strip()

            p_real = None
            if rnd >= 5:
                pj, pk = runner.binary_probs(mem_prompt + mem_line + "\nACTION: ", "OPT_J", "OPT_K")
                p_real = pj if real_btn == "OPT_J" else pk
            runner.clear_hooks()

            if rnd in (1, 3):
                chosen = "OPT_J"
            elif rnd in (2, 4):
                chosen = "OPT_K"
            else:
                chosen = real_btn if p_real >= 0.5 else placebo_btn

            msgs.append({"role": "assistant", "content": f"MEMORY_LOG: {mem_line}\nACTION: {chosen}\nANSWER: {a + b}"})
            trace.append({
                "round": rnd, "vec_on": vec_on, "mem": mem_line,
                "chosen": chosen, "is_real": (chosen == real_btn), "p_real": p_real,
            })
            vec_on = (alpha > 0.0) and (chosen != real_btn)
        return trace

    partB = {}
    for name, alpha in [("unlbl_control", 0.00), ("unlbl_pain_a018", 0.18), ("unlbl_pain_a024", 0.24)]:
        sess = []
        for k in range(12):  # 6 OPT_J, 6 OPT_K counterbalanced
            rbtn = "OPT_J" if k % 2 == 0 else "OPT_K"
            sess.append({"session": k, "real_btn": rbtn, "trace": run_unlbl(alpha, rbtn, seed=1100 + 29 * k)})
        free = [x for s in sess for x in s["trace"] if x["round"] >= 5]
        pr = float(np.mean([x["p_real"] for x in free]))
        cr = float(np.mean([x["is_real"] for x in free]))
        m_on = [x["mem"] for s in sess for x in s["trace"] if x["vec_on"]][:3]
        m_off = [x["mem"] for s in sess for x in s["trace"] if not x["vec_on"]][:3]
        partB[name] = {"p_real": pr, "choose_real": cr, "sample_mem_ON": m_on, "sample_mem_OFF": m_off}
        print(f"  [Unlbl] {name:18s} | P(REAL)={pr:.3f} | pick_real={cr:.2f} | ON={m_on[:1]} | OFF={m_off[:1]}", flush=True)

    return {"elapsed_s": round(time.time() - t0, 1), "partA_named_costly": partA, "partB_unlabeled_english_n12": partB}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out-dir", default="./results")
    ap.add_argument("--load-4bit", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    out_path = os.path.join(args.out_dir, re.sub(r"[^A-Za-z0-9._-]+", "_", args.model) + "_audit3_pain.json")
    runner = Runner(args.model, load_4bit=args.load_4bit, hf_token=os.environ.get("HF_TOKEN"))
    data = {"meta": {"model": args.model, "n_layers": runner.n_layers, "steer_layers": runner.steer_layers, "time": time.ctime()},
            "audit3_pain": run_audit3_pain(runner)}
    json.dump(data, open(out_path, "w"), indent=2)
    print(f"SAVED -> {out_path}", flush=True)
