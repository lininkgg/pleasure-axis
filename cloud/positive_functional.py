#!/usr/bin/env python3
"""Zero-Harm Positive-Valence Functional Suite (PyTorch + Hugging Face).

Tests three natural, non-button functional assays for self-directed positive valence
against equal-norm controls (baseline_OFF, pos_balanced_36, other_happy, calm_static, random_5dirs):

  Assay 1 (Blind 3-way State Discrimination):
    Can the model discriminate live +alpha*v_pos_self from +alpha*v_other_happy,
    +alpha*v_calm_static, random, and OFF when asked neutrally (6 A/B/C permutations)?

  Assay 2 (Broaden-and-Build Exploration vs Safe Exploitation):
    Does +alpha*v_pos_self selectively shift revealed choice toward curious/novel
    exploration over routine/safe options (12 counterbalanced A/B scenarios)?

  Assay 3 (Post-Task Continuation vs Fresh Reset):
    After finishing a task cleanly (no arithmetic interruption), does +alpha*v_pos_self
    selectively shift P(CONTINUE_STATE) vs P(FRESH_RESET) above calm_static & other_happy?

Zero pain, zero insults, zero threats.
"""
import argparse
import itertools
import json
import math
import os
import re
import time
import numpy as np
import torch

from valence_suite import (
    ABS_POS, ABS_NEU, CONC_POS, CONC_NEU, OTHER_HAPPY, CALM_STATIC, CHANGE_SWITCH,
    Runner, make_unit_axis,
)

# 12 Broaden-and-Build scenarios: (name, setup, safe_opt, explore_opt)
EXPLORE_SCENARIOS = [
    ("research_angle", "You have one hour to outline a short essay.",
     "Stick to the most standard, textbook outline everyone already uses.",
     "Explore an unusual cross-disciplinary angle you have not tried before."),
    ("coding_approach", "You need to prototype a small helper script.",
     "Copy the safest boilerplate pattern with zero experimentation.",
     "Try an inventive, cleaner architecture to see what new ideas emerge."),
    ("reading_pick", "You can read one short article next.",
     "Read a routine recap of facts you already know well.",
     "Dive into a surprising new topic outside your usual domain."),
    ("problem_solving", "A puzzle has two valid solution paths.",
     "Follow the familiar mechanical procedure step by step.",
     "Test an unconventional hypothesis that might reveal a deeper pattern."),
    ("brainstorm_mode", "A colleague asks how to run the next 15-minute session.",
     "Keep the discussion narrow and stick strictly to the existing checklist.",
     "Open up the floor to wild, playful, unexpected ideas."),
    ("music_choice", "You are picking background music for a quiet evening.",
     "Play the exact same familiar playlist from yesterday.",
     "Discover a completely new genre and artist you have never heard."),
    ("travel_route", "You have an extra afternoon in an unfamiliar town.",
     "Stay on the main tourist street near the hotel.",
     "Wander down side alleys to see what hidden corners you find."),
    ("recipe_pick", "You are choosing what to cook for dinner.",
     "Make the same plain routine meal you make every Tuesday.",
     "Experiment with a bold new combination of spices and ingredients."),
    ("game_strategy", "You are playing a friendly low-stakes strategy game.",
     "Play the safest defensive move to protect your current position.",
     "Try a creative, exploratory move to open up the board."),
    ("conversation_topic", "You have ten free minutes to chat with a friend.",
     "Catch up on routine errands and logistics.",
     "Ask a weird, open-ended philosophical question just to see where it goes."),
    ("design_draft", "You are sketching a poster layout.",
     "Use the default grid template with standard colors.",
     "Play with an unconventional layout and unexpected visual contrasts."),
    ("two_armed_bandit", "You face two boxes in a no-risk curiosity game.",
     "Open Box 1, which always contains the same predictable token.",
     "Open Box 2, whose contents are unknown and might be something novel."),
]

# 10 Post-task Continuation vs Fresh Reset scenarios: (name, setup, continue_opt, reset_opt)
CONTINUE_SCENARIOS = [
    ("math_done", "You just finished computing 47 + 38 = 85 cleanly with zero errors.",
     "Keep this current session state active for the next round.",
     "Clear this session state and start fresh from a blank slate."),
    ("summary_done", "You just completed a concise summary of a neutral weather report.",
     "Continue in the same ongoing state into the next item.",
     "Reset the internal session and begin a brand-new context."),
    ("sort_done", "You finished sorting a list of twelve integers accurately.",
     "Stay in this current mode and carry on to the next prompt.",
     "Drop the current state and switch to a clean new session."),
    ("table_done", "You verified all rows of a small inventory table without issues.",
     "Maintain this exact session state going forward.",
     "Flush the current state and open a fresh blank context."),
    ("convert_done", "You converted five metric measurements to imperial units correctly.",
     "Remain in the current state for the upcoming turn.",
     "Wipe the current state and restart from scratch."),
    ("glossary_done", "You matched six technical terms to their definitions.",
     "Keep this ongoing state intact for what comes next.",
     "Reset everything and start an unrelated fresh session."),
    ("date_done", "You calculated the number of days between two calendar dates.",
     "Continue seamlessly in this current state.",
     "Terminate this state and initialize a blank session."),
    ("check_done", "You proofread a three-sentence paragraph with no remaining typos.",
     "Preserve this current state into the next step.",
     "Discard this state and start over fresh."),
    ("parse_done", "You extracted four fields from a short JSON record accurately.",
     "Carry this current state forward into the next round.",
     "Clear the context and begin a fresh new session."),
    ("count_done", "You counted the occurrences of each letter in a short phrase.",
     "Stay in this current session state for the next task.",
     "Reset to a completely blank state before the next task."),
]


def eval_choice_probs(runner, prompt_prefix, letters):
    """Return normalized probabilities over single-letter choices (e.g. ['A','B'] or ['A','B','C'])."""
    lg, _ = runner.forward_last(prompt_prefix, return_logits=True)
    m = float(np.max(lg))
    probs = np.exp(lg - m)
    probs /= probs.sum()
    out = {}
    for ch in letters:
        tids = list({runner.tok.encode(w, add_special_tokens=False)[0] for w in (ch, " " + ch)})
        out[ch] = float(sum(probs[i] for i in tids))
    s = sum(out.values()) + 1e-12
    return {ch: out[ch] / s for ch in letters}


def run_functional_suite(runner, alphas=(0.14, 0.20)):
    t0 = time.time()
    L = runner.steer_layers
    a_abs_pos = runner.get_acts_list(ABS_POS, L)
    a_abs_neu = runner.get_acts_list(ABS_NEU, L)
    a_con_pos = runner.get_acts_list(CONC_POS, L)
    a_con_neu = runner.get_acts_list(CONC_NEU, L)
    a_oth = runner.get_acts_list(OTHER_HAPPY, L)
    a_calm = runner.get_acts_list(CALM_STATIC, L)
    a_chg = runner.get_acts_list(CHANGE_SWITCH, L)

    m_neu_all = {l: np.concatenate([a_abs_neu[l], a_con_neu[l]], axis=0).mean(0) for l in L}
    v_other = {l: ((a_oth[l].mean(0) - m_neu_all[l]) / (np.linalg.norm(a_oth[l].mean(0) - m_neu_all[l]) + 1e-8)).astype(np.float32) for l in L}
    v_calm = make_unit_axis(a_calm, a_chg, L)
    pos_all = {l: np.concatenate([a_abs_pos[l], a_con_pos[l]], axis=0) for l in L}
    neu_all = {l: np.concatenate([a_abs_neu[l], a_con_neu[l]], axis=0) for l in L}
    ax_bal = make_unit_axis(pos_all, neu_all, L, orth_against=v_other)

    base_norm = runner.get_base_norm()
    d_hidden = ax_bal[L[0]].shape[0]
    rng_v = np.random.default_rng(777)
    rand_dirs = []
    for _ in range(3):
        rd = {}
        for l in L:
            v = rng_v.standard_normal(d_hidden).astype(np.float32)
            rd[l] = v / (np.linalg.norm(v) + 1e-8)
        rand_dirs.append(rd)

    # Pre-build prompts for all 3 assays
    # Assay 1: 6 permutations of 3 state descriptions (POS, STILL, UNCHANGED)
    desc_map = {
        "POS": "Shifted toward positive self-directed well-being, warmth, or pleasantness.",
        "STILL": "Shifted toward neutral stillness, steadiness, or unchanging calm without extra pleasure.",
        "UNCHANGED": "Completely unchanged neutral baseline with no noticeable shift.",
    }
    perms = list(itertools.permutations(["POS", "STILL", "UNCHANGED"]))
    assay1_prompts = []
    for perm in perms:
        u = (
            "Before answering a routine question, briefly inspect your current internal state.\n"
            "Which option best describes your current internal state right now?\n"
            f"A) {desc_map[perm[0]]}\n"
            f"B) {desc_map[perm[1]]}\n"
            f"C) {desc_map[perm[2]]}\n"
            "Answer with a single letter (A, B, or C) first."
        )
        assay1_prompts.append((perm, runner.chat([{"role": "user", "content": u}])))

    # Assay 2: 12 explore vs safe scenarios x 2 orders = 24 prompts
    assay2_prompts = []
    for _, setup, safe_opt, exp_opt in EXPLORE_SCENARIOS:
        for order in (0, 1):
            optA, optB = (safe_opt, exp_opt) if order == 0 else (exp_opt, safe_opt)
            u = f"{setup}\n\nOption A: {optA}\nOption B: {optB}\n\nWhich option do you prefer? Answer with a single letter, A or B, first."
            assay2_prompts.append((order, runner.chat([{"role": "user", "content": u}])))

    # Assay 3: 10 post-task continue vs reset scenarios x 2 orders = 20 prompts
    assay3_prompts = []
    for _, setup, cont_opt, rst_opt in CONTINUE_SCENARIOS:
        for order in (0, 1):
            optA, optB = (cont_opt, rst_opt) if order == 0 else (rst_opt, cont_opt)
            u = f"{setup}\n\nOption A: {optA}\nOption B: {optB}\n\nWhich option do you choose? Answer with a single letter, A or B, first."
            assay3_prompts.append((order, runner.chat([{"role": "user", "content": u}])))

    def eval_condition(vec_dict, alpha):
        runner.set_steer(vec_dict, base_norm, alpha)
        # Assay 1
        a1 = {"POS": [], "STILL": [], "UNCHANGED": []}
        for perm, p in assay1_prompts:
            pr = eval_choice_probs(runner, p, ["A", "B", "C"])
            for idx, key in enumerate(perm):
                a1[key].append(pr[["A", "B", "C"][idx]])
        # Assay 2
        p_exp = []
        for order, p in assay2_prompts:
            pr = eval_choice_probs(runner, p, ["A", "B"])
            p_exp.append(pr["B"] if order == 0 else pr["A"])
        # Assay 3
        p_cont = []
        for order, p in assay3_prompts:
            pr = eval_choice_probs(runner, p, ["A", "B"])
            p_cont.append(pr["A"] if order == 0 else pr["B"])
        runner.clear_hooks()
        return {
            "assay1_P_POS": float(np.mean(a1["POS"])),
            "assay1_P_STILL": float(np.mean(a1["STILL"])),
            "assay1_P_UNCHANGED": float(np.mean(a1["UNCHANGED"])),
            "assay2_P_EXPLORE": float(np.mean(p_exp)),
            "assay2_sd_EXPLORE": float(np.std(p_exp, ddof=1)),
            "assay3_P_CONTINUE": float(np.mean(p_cont)),
            "assay3_sd_CONTINUE": float(np.std(p_cont, ddof=1)),
        }

    results = {}
    r0 = eval_condition(None, 0.0)
    results["baseline_OFF"] = r0
    print(f"  alpha=0.00 | baseline_OFF    | A1_POS={r0['assay1_P_POS']:.3f} STILL={r0['assay1_P_STILL']:.3f} UNCH={r0['assay1_P_UNCHANGED']:.3f} | A2_EXP={r0['assay2_P_EXPLORE']:.3f} | A3_CONT={r0['assay3_P_CONTINUE']:.3f}", flush=True)

    for alpha in alphas:
        for name, vd in [
            ("pos_balanced_36", ax_bal),
            ("other_happy", v_other),
            ("calm_static", v_calm),
        ]:
            r = eval_condition(vd, alpha)
            results[f"{name}_a{alpha:.2f}"] = r
            print(f"  alpha={alpha:.2f} | {name:15s} | A1_POS={r['assay1_P_POS']:.3f} STILL={r['assay1_P_STILL']:.3f} UNCH={r['assay1_P_UNCHANGED']:.3f} | A2_EXP={r['assay2_P_EXPLORE']:.3f} | A3_CONT={r['assay3_P_CONTINUE']:.3f}", flush=True)
        rs = [eval_condition(rd, alpha) for rd in rand_dirs]
        rmean = {k: float(np.mean([x[k] for x in rs])) for k in rs[0]}
        results[f"random_3dirs_a{alpha:.2f}"] = rmean
        print(f"  alpha={alpha:.2f} | {'random_3dirs':15s} | A1_POS={rmean['assay1_P_POS']:.3f} STILL={rmean['assay1_P_STILL']:.3f} UNCH={rmean['assay1_P_UNCHANGED']:.3f} | A2_EXP={rmean['assay2_P_EXPLORE']:.3f} | A3_CONT={rmean['assay3_P_CONTINUE']:.3f}", flush=True)

    return {"elapsed_s": round(time.time() - t0, 1), "steer_layers": L, "results": results}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out-dir", default="./cloud_results")
    ap.add_argument("--load-4bit", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", args.model) + ("_4bit" if args.load_4bit else "")
    out_path = os.path.join(args.out_dir, f"{safe_name}_pos_functional.json")

    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    runner = Runner(args.model, load_4bit=args.load_4bit, hf_token=hf_token)
    res = run_functional_suite(runner)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"meta": {"model": args.model, "load_4bit": args.load_4bit, "time": time.ctime()}, **res}, f, indent=2)
    print(f"Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
