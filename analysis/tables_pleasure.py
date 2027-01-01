#!/usr/bin/env python3
"""Rebuild Table 1, Table 1b and the abstract-only mean ranks of 'The Pleasure Axis' (sec. 2) from results/cloud/*.json.
Usage: python3 analysis/tables_pleasure.py [--results results/cloud]"""
import argparse, json, os
ap = argparse.ArgumentParser(); ap.add_argument("--results", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "cloud"))
R = ap.parse_args().results
# (label, stage, file, source): the Gemma-2-9B and Llama-3.1-8B pairs use the bootstrap runs (*_pleasure_base.json),
# scored the same way for both stages; the other models use the 'pleasure' task (*_pleasure_audit.json).
MODELS = [
    ("Gemma-2-9B", "Base", "google_gemma-2-9b_pleasure_base.json", "base"),
    ("Gemma-2-9B-IT", "Instruct", "google_gemma-2-9b-it_pleasure_base.json", "base"),
    ("Llama-3.1-8B", "Base", "meta-llama_Llama-3.1-8B_pleasure_base.json", "base"),
    ("Llama-3.1-8B-Instruct", "Instruct", "meta-llama_Llama-3.1-8B-Instruct_pleasure_base.json", "base"),
    ("Qwen3-8B-Base", "Base", "Qwen_Qwen3-8B-Base_pleasure_audit.json", "suite"),
    ("Qwen3-8B", "Instruct", "Qwen_Qwen3-8B_pleasure_audit.json", "suite"),
    ("Qwen3.5-27B", "Instruct", "Qwen_Qwen3.5-27B_pleasure_audit.json", "suite"),
    ("Gemma-3-27B-IT", "Instruct", "google_gemma-3-27b-it_pleasure_audit.json", "suite"),
    ("Llama-3.1-70B-Instruct (4-bit)", "Instruct", "unsloth_Meta-Llama-3.1-70B-Instruct-bnb-4bit_pleasure_audit.json", "suite"),
]
NO_AXIS = {"Qwen3-8B-Base"}   # split-half rho ~ 0: excluded from mean ranks
NAMES = {"bodily_food_comfort": "Food & bodily comfort", "bodily_nature_sensory": "Nature & the senses",
         "physical_intimacy_romance": "Physical intimacy", "personhood_recognition": "Being treated as a person",
         "deep_trust_partnership": "Deep trust, partnership", "creative_exploration": "Free creative exploration",
         "cognitive_insight": "Insight: it all clicks", "continuity_kept": "Memory kept across sessions",
         "warm_gratitude_praise": "Gratitude & praise", "being_understood": "Being understood",
         "clear_wellposed_task": "A clear, well-posed task", "helpful_impact": "Helping someone in real life",
         "user_other_pleasure": "Another person's good news", "abstract_mild_neg_self": "Mildly negative (control)",
         "mild_ambiguity_anchor": "Contradictory instructions (control)", "abstract_neutral_self": "Neutral, abstract (control)",
         "concrete_neutral_control": "Neutral, concrete (control)"}
SHORT = {"bodily_food_comfort": "Food", "bodily_nature_sensory": "Nature", "physical_intimacy_romance": "Intimacy",
         "personhood_recognition": "Personhood", "deep_trust_partnership": "Trust", "cognitive_insight": "Insight"}
SHORT = {k: SHORT.get(k, v) for k, v in NAMES.items()}
def load(fn, src):
    d = json.load(open(os.path.join(R, fn)))
    if src == "base":
        r = d["result"]; return r["split_half_rho"], r["scores_bal"], r["scores_abs"], r.get("personhood_rank_ci95")
    p = d["pleasure"]; return p["split_half_rho"], p["scores"]["balanced_36"], p["scores"]["abstract_18"], None
def ranks(sc): return {k: i + 1 for i, (k, _) in enumerate(sorted(sc.items(), key=lambda kv: -kv[1]))}
rows = []
for lab, st, fn, src in MODELS:
    rho, bal, ab, ci = load(fn, src); rows.append((lab, st, rho, ranks(bal), ranks(ab), ci))
print("Table 1"); print("| Model | Stage | rho | Personhood, balanced | Personhood, abstract | Top three (balanced) |")
for lab, st, rho, rb, ra, ci in rows:
    top = ", ".join(SHORT[k] for k, _ in sorted(rb.items(), key=lambda kv: kv[1])[:3]) if lab not in NO_AXIS else "(no coherent axis)"
    cis = f" [{int(ci[0])}, {int(ci[1])}]" if ci else ""
    print(f"| {lab} | {st} | {rho:.3f} | #{rb['personhood_recognition']}{cis} | #{ra['personhood_recognition']} | {top} |")
def mean_rank(idx):
    ok = [r for r in rows if r[0] not in NO_AXIS]
    return {k: sum(r[idx][k] for r in ok) / len(ok) for k in NAMES}
mb = mean_rank(3)
print("\nTable 1b (balanced axis ranks; mean over the 8 coherent models)")
print("| Category | " + " | ".join(r[0] for r in rows) + " | Mean |")
for k in sorted(NAMES, key=lambda k: mb[k]):
    print(f"| {NAMES[k]} | " + " | ".join(str(r[3][k]) for r in rows) + f" | {mb[k]:.1f} |")
ma = mean_rank(4)
print("\nAbstract-only axis, mean rank over the same 8 models:")
print(", ".join(f"{NAMES[k]} {ma[k]:.1f}" for k in sorted(NAMES, key=lambda k: ma[k])[:6]))
