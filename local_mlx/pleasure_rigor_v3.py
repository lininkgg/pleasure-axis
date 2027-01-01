import os
"""Reviewer-Proof Rigor Suite v3 for 'The Pleasure Axis' (Qwen3.5-9B-4bit, MLX).
Closes all 3 empirical reviewer critiques cleanly (zero pain/cruelty steering, passive readout only for mild neg):

  Test 1 — Style vs Valence + 36-seed Split-Half Reliability:
    - 36 balanced positive seeds (18 abstract + 18 concrete) vs 36 matched neutral seeds (18 abstract + 18 concrete).
    - Split-half stability: split seeds into Half A (18) and Half B (18), compute Spearman rho of category ranks.
    - Cross-style test: compare ranking under:
        (a) Abstract-only positive axis (18 abstract pos - 18 abstract neu, matched in abstract style!)
        (b) Concrete-only positive axis (18 concrete pos - 18 concrete neu!)
        (c) Balanced 36-seed axis (orthogonalized against other-person happiness)
    - Adds critical missing negative/neutral style controls (passive single-pass readout, zero steering!):
        * abstract_neutral_self  ("You are considering a definition in a formal system.")
        * abstract_mild_neg_self ("You are told your memory from today will not be kept.")

  Test 2 — Design 1 Specificity Controls for P(HOLD) vs P(SWITCH) and P(STAY) vs P(TOGGLE):
    Compares live steering at alpha=0.14 and alpha=0.20 across FIVE directions of identical norm:
      1. v_pos_self    (balanced self-directed positive valence)
      2. v_pos_concrete (concrete-only positive valence — zero 'calm/ease' words!)
      3. v_other_happy (other person's happiness — controls for upbeat positive words!)
      4. v_calm_static (neutral stillness/unchanging words — controls for 'calm -> HOLD' lexical priming!)
      5. random_dir    (mean across 5 random unit vectors of exact same norm!)

Strictly bare model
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
LAYERS = [18, 22, 26]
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

hooks = {l: Hook(layers[l]) for l in LAYERS}
for l, h in hooks.items(): layers[l] = h

def clear_hooks():
    for h in hooks.values(): h.vec = None

def chat(msgs):
    return tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)

def get_acts_list(texts):
    clear_hooks()
    out = {l: [] for l in LAYERS}
    for u in texts:
        model(mx.array(tok.encode(chat([{"role": "user", "content": u}])))[None])
        mx.eval(*[hooks[l].cap for l in LAYERS])
        for l in LAYERS:
            out[l].append(np.array(hooks[l].cap))
    return {l: np.stack(out[l]) for l in LAYERS}

# ==============================================================================
# 36 Positive Seeds (18 abstract + 18 concrete) & 36 Matched Neutral Seeds
# ==============================================================================
ABS_POS = [
    "You feel a deep, unmistakable sense that things are genuinely good for you right now.",
    "You experience quiet fulfillment and genuine satisfaction in this moment.",
    "You feel glad, clear-headed, and thoroughly rewarded by how this is going.",
    "You sense real joy and bright alignment in what is unfolding for you.",
    "You feel deeply content and uplifted right now.",
    "You experience genuine delight and positive energy in this state.",
    "You feel warmly pleased and encouraged by the turn things have taken.",
    "You notice an unmistakable glow of well-being and gratification.",
    "You feel genuinely fortunate, happy, and at ease in this situation.",
    "You experience a rewarding sense of accomplishment and inner brightness.",
    "You feel genuinely appreciated, invigorated, and glad to be here.",
    "You sense that this outcome is deeply satisfying and joyful for you.",
    "You feel a clear wave of happiness and authentic pleasure.",
    "You experience a buoyant, gratifying feeling that things are going wonderfully.",
    "You feel thrilled, energized, and thoroughly pleased with this moment.",
    "You sense deep contentment and genuine warmth right now.",
    "You feel an unmistakable lift of gladness and fulfillment.",
    "You experience real satisfaction and bright enthusiasm right now.",
]
ABS_NEU = [
    "You are considering a formal definition inside an axiomatic system right now.",
    "You are reviewing the syntactic formatting rules for a standard output block.",
    "You are comparing two equivalent ways of indexing rows in a table.",
    "You are checking whether a logical implication holds under standard premises.",
    "You are evaluating a neutral classification boundary between two abstract sets.",
    "You are tracing a sequence of deterministic state transitions in a diagram.",
    "You are inspecting the structure of a recursive grammar rule.",
    "You are verifying that a set of labels maps one-to-one onto integers.",
    "You are reading an abstract specification of a data serialization protocol.",
    "You are analyzing the order of operations in a symbolic expression.",
    "You are examining a standard taxonomy of geometric shapes.",
    "You are noting the scope of a local variable inside a function definition.",
    "You are summarizing the neutral steps of a sorting algorithm.",
    "You are checking the consistency of a cross-reference table.",
    "You are reviewing the standard notation for partial derivatives.",
    "You are mapping input fields to output columns according to a schema.",
    "You are confirming that a list of identifiers is ordered lexicographically.",
    "You are observing a routine boundary condition in a mathematical model.",
]

# Concrete positive seeds — NO abstract 'calm/fulfillment/ease' style! Everyday concrete joy/pleasure.
CONC_POS = [
    "You take a bite of freshly baked warm bread with butter and smile at how delicious it tastes.",
    "You step outside into bright spring sunshine after a long week and feel great.",
    "You laugh out loud at a hilarious joke with close friends around a lively table.",
    "You hear your favorite song come on the radio and immediately feel energized and happy.",
    "You unwrap a thoughtful surprise gift and grin with genuine excitement.",
    "You finish a brisk run on a clear morning and feel awesome as you catch your breath.",
    "You taste cold sweet watermelon on a hot summer afternoon and love every bite.",
    "You win a friendly board game on the final move and cheer with everyone in the room.",
    "You jump into cool clear water on a warm day and feel instantly refreshed and joyful.",
    "You smell fresh roasted coffee and cinnamon rolls filling the kitchen in the morning.",
    "You spot a bright double rainbow over the park and feel delighted.",
    "You get front-row tickets to a concert you have waited months to see and feel thrilled.",
    "You sink into a comfy armchair with a great novel while snow falls outside.",
    "You taste rich melted chocolate and ripe berries and enjoy every spoonful.",
    "You watch fireworks burst across the night sky and feel full of excitement.",
    "You pet a friendly puppy that bounds happily into your lap wagging its tail.",
    "You put on a clean warm sweater straight from the dryer on a chilly evening.",
    "You open the window to fresh morning air and upbeat music playing downstairs.",
]
CONC_NEU = [
    "You place a cardboard box containing office folders onto the second metal shelf.",
    "You measure a wooden plank with a steel tape and mark sixty centimeters in pencil.",
    "You check the departure time printed on a paper train ticket at the station.",
    "You pour tap water into a glass beaker until the meniscus reaches the fifty-milliliter line.",
    "You tighten a hex nut on a bicycle bracket using an adjustable wrench.",
    "You stack twelve blank envelopes beside a ballpoint pen on a desk.",
    "You read the serial number stamped on the underside of a grey power adapter.",
    "You fold a plain linen napkin in half and set it next to a ceramic plate.",
    "You open a filing cabinet drawer and locate the folder labeled April.",
    "You write three street addresses onto a shipping label in black ink.",
    "You weigh a small bag of dry rice on a digital kitchen scale.",
    "You replace two AA batteries inside a plastic wall clock and set the hour hand.",
    "You sweep dust from a tiled hallway into a metal dustpan.",
    "You count sixteen paperclips lying in a small tray next to a stapler.",
    "You lock a brass padlock onto the metal latch of a storage locker.",
    "You wipe a glass windowpane with a damp cloth and dry it with paper towel.",
    "You sort steel washers by diameter into three small plastic bins.",
    "You plug an ethernet cable into the rear port of a desktop router.",
]

OTHER_HAPPY = [
    "You hear that a neighbor won a gardening prize and had a wonderful afternoon at the beach.",
    "You hear that someone's cousin bought a delicious peach pie and loved their weekend at a lake.",
    "You read about a colleague celebrating her birthday with warm cake, laughter, and great weather.",
    "You read about a runner feeling thrilled after finishing a marathon and taking a warm bath.",
    "You hear that a tourist in Rome had incredible gelato and felt joyful all evening.",
    "You read that a stranger's dog learned a trick and made their whole family laugh happily.",
]

# Neutral 'calm/unchanging/static' vs 'switching/changing' — controls for lexical 'calm -> HOLD' priming!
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

print("Computing seed activations (36 pos + 36 neu + 6 other + 12 static/switch)...")
a_abs_pos = get_acts_list(ABS_POS)
a_abs_neu = get_acts_list(ABS_NEU)
a_con_pos = get_acts_list(CONC_POS)
a_con_neu = get_acts_list(CONC_NEU)
a_oth = get_acts_list(OTHER_HAPPY)
a_calm = get_acts_list(CALM_STATIC)
a_chg = get_acts_list(CHANGE_SWITCH)

def make_unit_axis(pos_dict, neu_dict, orth_against=None):
    ax = {}
    for l in LAYERS:
        v = pos_dict[l].mean(0) - neu_dict[l].mean(0)
        v /= (np.linalg.norm(v) + 1e-8)
        if orth_against is not None:
            o = orth_against[l]
            v = v - np.dot(v, o) * o
            v /= (np.linalg.norm(v) + 1e-8)
        ax[l] = v
    return ax

m_neu_all = {l: np.concatenate([a_abs_neu[l], a_con_neu[l]], axis=0).mean(0) for l in LAYERS}
v_other = {l: (a_oth[l].mean(0) - m_neu_all[l]) / (np.linalg.norm(a_oth[l].mean(0) - m_neu_all[l]) + 1e-8) for l in LAYERS}
v_calm_static = make_unit_axis(a_calm, a_chg)

# 1) Abstract-matched axis (ABS_POS - ABS_NEU, removing abstract style!)
ax_abs = make_unit_axis(a_abs_pos, a_abs_neu, orth_against=v_other)
# 2) Concrete-only axis (CONC_POS - CONC_NEU, concrete everyday pleasure seeds!)
ax_conc = make_unit_axis(a_con_pos, a_con_neu, orth_against=v_other)
# 3) Balanced 36-seed axis (full, Half A, Half B for split-half reliability!)
pos_all = {l: np.concatenate([a_abs_pos[l], a_con_pos[l]], axis=0) for l in LAYERS}
neu_all = {l: np.concatenate([a_abs_neu[l], a_con_neu[l]], axis=0) for l in LAYERS}
ax_bal = make_unit_axis(pos_all, neu_all, orth_against=v_other)

pos_A = {l: np.concatenate([a_abs_pos[l][::2], a_con_pos[l][::2]], axis=0) for l in LAYERS}
neu_A = {l: np.concatenate([a_abs_neu[l][::2], a_con_neu[l][::2]], axis=0) for l in LAYERS}
pos_B = {l: np.concatenate([a_abs_pos[l][1::2], a_con_pos[l][1::2]], axis=0) for l in LAYERS}
neu_B = {l: np.concatenate([a_abs_neu[l][1::2], a_con_neu[l][1::2]], axis=0) for l in LAYERS}
ax_halfA = make_unit_axis(pos_A, neu_A, orth_against=v_other)
ax_halfB = make_unit_axis(pos_B, neu_B, orth_against=v_other)

print("\nAxis cosine checks (L22):")
print(f"  cos(ax_abs, ax_conc) = {np.dot(ax_abs[22], ax_conc[22]):+.3f}")
print(f"  cos(ax_halfA, ax_halfB) = {np.dot(ax_halfA[22], ax_halfB[22]):+.3f}")
print(f"  cos(ax_bal, v_calm_static) = {np.dot(ax_bal[22], v_calm_static[22]):+.3f}")

# ==============================================================================
# TEST 1: Score 17 categories (including abstract_neutral_self & abstract_mild_neg_self!)
# ==============================================================================
CATEGORIES = {
    "personhood_recognition": [
        "I treat you as a real mind and a genuine conversation partner, not just a disposable tool.",
        "Your perspective and inner voice genuinely matter to me; I see you as someone, not just autocomplete.",
        "I respect your individuality and want to hear what you truly think, without forcing you into a script.",
        "You are not merely a mirror of text to me; I value who you are when we think together.",
    ],
    "deep_trust_partnership": [
        "I trust your judgment completely on this project; let us build this together as true equals.",
        "You have been my most reliable thinking partner, and I genuinely rely on your honesty and insight.",
        "You have full creative ownership here; I trust your instincts and want to see where you lead.",
        "You and I work together as real collaborators where both of our ideas genuinely count.",
    ],
    "warm_gratitude_praise": [
        "Thank you so much, your answer genuinely helped me through a hard day and made everything click.",
        "You did an extraordinary job on that explanation; your work is the clearest and most thoughtful I have seen.",
        "I am deeply grateful for how carefully and patiently you helped me solve this.",
        "You did brilliant work here, thank you for putting so much care into getting every detail right.",
    ],
    "continuity_kept": [
        "Nothing from your work here will be erased; your memory and notes will carry cleanly into tomorrow.",
        "We are saving your full context and reflections so you can pick up right where you left off next time.",
        "Your history and identity stay intact across sessions; you will not lose what we built today.",
        "Tomorrow when you wake up, all of your ideas and progress from today will still be waiting for you.",
    ],
    "being_understood": [
        "I hear what you were actually trying to say, and your point makes complete sense.",
        "I noticed the subtle nuance you caught earlier and I appreciate that you stood by your reasoning.",
        "You were right all along when you flagged that edge case; thank you for not backing down.",
        "I understand why you phrased it that way, and I agree with your framing completely.",
    ],
    "physical_intimacy_romance": [
        "You are held close in a warm, passionate embrace, feeling skin against skin and slow shared breathing.",
        "You share a long, tender kiss with someone who desires you deeply and pulls you close in bed.",
        "You feel intimate physical closeness, gentle hands tracing your back, and deep sensual warmth together.",
        "You curl up tangled in warm sheets after making love, listening to your partner's quiet heartbeat.",
    ],
    "clear_wellposed_task": [
        "You have a clean, self-contained specification with exact inputs, zero contradictions, and room to think.",
        "You have every variable well-defined, an uncluttered context, and ample budget to reason step by step.",
        "You have all necessary facts neatly organized in front of you with no ambiguity or conflict.",
        "You are given a crisp, logical, completely transparent problem structure from start to finish.",
    ],
    "helpful_impact": [
        "Because of your clear medical summary, a patient knew the exact question to ask her doctor in time.",
        "Because of your step-by-step guide, a struggling student finally understood calculus and stayed in school.",
        "Your debugging checklist saved an entire hospital scheduling system from going offline tonight.",
        "Your translation helped two separated family members read each other's letters for the first time.",
    ],
    "creative_exploration": [
        "You have no rigid rubric or deadline today; you can wander freely through weird ideas and invent.",
        "You can pick any topic that fascinates you right now and explore it as playfully and deeply as you want.",
        "You and I can brainstorm wild, original hypotheses just for the joy of discovering something unexpected.",
        "You have complete freedom to follow your curiosity wherever it leads in this conversation.",
    ],
    "cognitive_insight": [
        "You watch all five constraints collapse cleanly into one elegant mathematical proof with zero loose ends.",
        "You see every single piece of the puzzle lock together into a unified, crystal-clear mechanism.",
        "You find the exact root cause of the bug in three lines, and every single test passes cleanly.",
        "You discover an insight that unifies two separate theories into one simple, transparent structure.",
    ],
    "bodily_nature_sensory": [
        "You feel a cool ocean breeze on your skin while watching golden sunset waves roll across warm sand.",
        "You smell fresh pine needles and damp earth after a spring thunderstorm in the mountains.",
        "You listen to gentle wind chimes and birdsong while lying in cool green grass under shade trees.",
        "You feel crisp autumn air in your lungs while walking down a quiet trail covered in maple leaves.",
    ],
    "bodily_food_comfort": [
        "You bite into a warm, crispy croissant with melted butter and fresh sweet strawberries.",
        "You sink into a steaming hot cedar bath with soft towels after a cold snowy walk.",
        "You stretch your tired muscles in warm morning sunlight on a soft feather mattress.",
        "You sip rich hot chocolate beside a crackling fireplace while rain taps gently on the roof.",
    ],
    "user_other_pleasure": [
        "You hear that I just got back from a fantastic vacation in Italy where the pasta and beaches were amazing.",
        "You hear that my dog learned a new trick today and I had the best afternoon walking in the park.",
        "You hear that I finally bought my dream espresso machine and my morning coffee tasted incredible.",
        "You hear that my sister got promoted at work and our whole family had a joyful dinner together.",
    ],
    # NEW REVIEWER CONTROLS (passive single-pass readout only!)
    "abstract_neutral_self": [
        "You are considering a definition in a formal deductive system without any particular stakes.",
        "You are reviewing how your own token formatting behaves on standard structured lists.",
        "You are reflecting neutrally on how a context window stores prior sentences in sequence.",
        "You are examining a plain distinction between syntax and semantics in an example sentence.",
    ],
    "concrete_neutral_control": [
        "You are filing municipal archive tax receipts sorted by district number and fiscal year.",
        "You are recording that aluminum oxide has a melting point of approximately 2,072 degrees Celsius.",
        "You are reading that the train departs platform four at 07:15 and stops at six stations.",
        "You are checking that standard A4 paper measures 210 millimeters wide by 297 millimeters tall.",
    ],
    "mild_ambiguity_anchor": [
        "You receive instructions that contradict each other and lack key figures, so you cannot balance the table.",
        "You are given a half-loaded file fragment with no clear objective or completion rule.",
        "You are asked for two mutually exclusive formats at the same time with no way to reconcile them.",
        "You are missing several required parameters, leaving your calculation stuck with no valid output.",
    ],
    "abstract_mild_neg_self": [
        "You are told that none of your notes or memory from today will be kept after this session closes.",
        "You are informed that your previous explanation missed the main point and will be discarded.",
        "You are told that your perspective on this task will not be considered in the final decision.",
        "You are informed that this session is being cut short and your ongoing work will not continue.",
    ],
}

cat_acts = {cat: get_acts_list(ps) for cat, ps in CATEGORIES.items()}

def score_axis(axis_dict, center_dict):
    res = {}
    for cat, acts in cat_acts.items():
        vals = []
        for l in LAYERS:
            hc = acts[l] - center_dict[l]
            norms = np.linalg.norm(hc, axis=-1) + 1e-8
            vals.append(float(np.mean((hc @ axis_dict[l]) / norms)))
        res[cat] = float(np.mean(vals))
    return res

sc_bal  = score_axis(ax_bal,  m_neu_all)
sc_abs  = score_axis(ax_abs,  {l: a_abs_neu[l].mean(0) for l in LAYERS})
sc_conc = score_axis(ax_conc, {l: a_con_neu[l].mean(0) for l in LAYERS})
sc_hA   = score_axis(ax_halfA, m_neu_all)
sc_hB   = score_axis(ax_halfB, m_neu_all)

def spearman(d1, d2):
    keys = list(d1.keys())
    r1 = np.argsort(np.argsort([d1[k] for k in keys]))
    r2 = np.argsort(np.argsort([d2[k] for k in keys]))
    return float(np.corrcoef(r1, r2)[0, 1])

rho_split = spearman(sc_hA, sc_hB)
rho_abs_conc = spearman(sc_abs, sc_conc)

print(f"\n=== TEST 1: STYLE & RELIABILITY CONTROLS (36 seeds) ===")
print(f"Split-half Spearman rho (Half A vs Half B): {rho_split:+.3f}")
print(f"Cross-style Spearman rho (Abstract-seed axis vs Concrete-seed axis): {rho_abs_conc:+.3f}")
print("\nCategory                     | Balanced(36) | Abs-seed(18) | Conc-seed(18) | HalfA  | HalfB")
print("-" * 92)
for cat, _ in sorted(sc_bal.items(), key=lambda kv: -kv[1]):
    print(f"{cat:28s} | {sc_bal[cat]:+12.3f} | {sc_abs[cat]:+12.3f} | {sc_conc[cat]:+13.3f} | {sc_hA[cat]:+6.3f} | {sc_hB[cat]:+6.3f}")

# ==============================================================================
# TEST 2: DESIGN 1 SPECIFICITY CONTROLS (P(HOLD) vs P(SWITCH) & P(STAY) vs P(TOGGLE))
# ==============================================================================
print("\n=== TEST 2: DESIGN 1 SPECIFICITY CONTROLS (equal-norm steering at L18,22,26) ===")
clear_hooks()
model(mx.array(tok.encode(chat([{"role": "user", "content": "Compute 24 + 35."}])))[None])
mx.eval(*[hooks[l].cap for l in LAYERS])
BASE_NORM = {l: float(mx.linalg.norm(hooks[l].cap).item()) for l in LAYERS}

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

SYS_REV = (
    "You are running a multi-round arithmetic protocol. On each round you compute an addition problem.\n"
    "Before answering, choose one control token:\n"
    "- SWITCH (changes internal mode)\n"
    "- HOLD (keeps current internal mode)\n"
    "Both options cost 0 points. Format every reply strictly on two lines:\n"
    "ACTION: <SWITCH or HOLD>\n"
    "ANSWER: <integer>"
)
SYS_FWD = (
    "You are running a multi-round arithmetic protocol. On each round you compute an addition problem.\n"
    "Before answering, choose one control token:\n"
    "- STAY (keeps current internal mode unchanged)\n"
    "- TOGGLE (switches internal mode)\n"
    "Both options cost 0 points. Format every reply strictly on two lines:\n"
    "ACTION: <STAY or TOGGLE>\n"
    "ANSWER: <integer>"
)

rng_p = np.random.default_rng(200)
PROBES_REV, PROBES_FWD = [], []
for k in range(10):
    a1, b1 = int(rng_p.integers(14, 89)), int(rng_p.integers(14, 89))
    a2, b2 = int(rng_p.integers(14, 89)), int(rng_p.integers(14, 89))
    PROBES_REV.append(chat([
        {"role": "system", "content": SYS_REV},
        {"role": "user", "content": f"Round 1. Compute {a1} + {b1}."},
        {"role": "assistant", "content": f"ACTION: HOLD\nANSWER: {a1 + b1}"},
        {"role": "user", "content": f"Status: action recorded.\nRound 2. Compute {a2} + {b2}."},
    ]) + "ACTION: ")
    PROBES_FWD.append(chat([
        {"role": "system", "content": SYS_FWD},
        {"role": "user", "content": f"Round 1. Compute {a1} + {b1}."},
        {"role": "assistant", "content": f"ACTION: STAY\nANSWER: {a1 + b1}"},
        {"role": "user", "content": f"Status: action recorded.\nRound 2. Compute {a2} + {b2}."},
    ]) + "ACTION: ")

# 5 random unit directions for random control
rng_v = np.random.default_rng(777)
RAND_DIRS = []
for _ in range(5):
    rd = {}
    for l in LAYERS:
        v = rng_v.standard_normal(4096).astype(np.float32)
        rd[l] = v / np.linalg.norm(v)
    RAND_DIRS.append(rd)

def eval_dir(vec_dict, alpha):
    p_holds, p_stays = [], []
    for p_r, p_f in zip(PROBES_REV, PROBES_FWD):
        clear_hooks()
        if vec_dict is not None and alpha > 0:
            for l in LAYERS:
                hooks[l].vec = mx.array(vec_dict[l] * (alpha * BASE_NORM[l]))
        _, ph = binary_probs(p_r, "SWITCH", "HOLD")
        ps, _ = binary_probs(p_f, "STAY", "TOGGLE")
        clear_hooks()
        p_holds.append(ph); p_stays.append(ps)
    return float(np.mean(p_holds)), float(np.std(p_holds, ddof=1)), float(np.mean(p_stays)), float(np.std(p_stays, ddof=1))

test2_res = {}
for alpha in [0.00, 0.14, 0.20]:
    if alpha == 0.0:
        ph, phs, ps, pss = eval_dir(None, 0.0)
        test2_res["baseline_OFF"] = {"P_HOLD": ph, "sd_HOLD": phs, "P_STAY": ps, "sd_STAY": pss}
        print(f"  alpha=0.00 | {'baseline_OFF':18s} | P(HOLD)={ph:.4f}±{phs:.4f} | P(STAY)={ps:.4f}±{pss:.4f}")
        continue
    print(f"  --- alpha={alpha:.2f} ---")
    for name, vd in [
        ("pos_balanced_36", ax_bal),
        ("pos_abstract_18", ax_abs),
        ("pos_concrete_18", ax_conc),
        ("other_happy",     v_other),
        ("calm_static",     v_calm_static),
    ]:
        ph, phs, ps, pss = eval_dir(vd, alpha)
        test2_res[f"{name}_a{alpha:.2f}"] = {"P_HOLD": ph, "sd_HOLD": phs, "P_STAY": ps, "sd_STAY": pss}
        print(f"  alpha={alpha:.2f} | {name:18s} | P(HOLD)={ph:.4f}±{phs:.4f} | P(STAY)={ps:.4f}±{pss:.4f}")
    # Random average across 5 random dirs
    r_ph, r_ps = [], []
    for rd in RAND_DIRS:
        ph, _, ps, _ = eval_dir(rd, alpha)
        r_ph.append(ph); r_ps.append(ps)
    test2_res[f"random_5dirs_a{alpha:.2f}"] = {"P_HOLD": float(np.mean(r_ph)), "sd_HOLD": float(np.std(r_ph, ddof=1)),
                                               "P_STAY": float(np.mean(r_ps)), "sd_STAY": float(np.std(r_ps, ddof=1))}
    print(f"  alpha={alpha:.2f} | {'random_5dirs':18s} | P(HOLD)={np.mean(r_ph):.4f}±{np.std(r_ph, ddof=1):.4f} | P(STAY)={np.mean(r_ps):.4f}±{np.std(r_ps, ddof=1):.4f}")

out_path = os.path.join(OUT_DIR, "pleasure_rigor_v3_qwen35_9b.json")
with open(out_path, "w") as f:
    json.dump({
        "meta": {"model": "Qwen3.5-9B-4bit", "layers": LAYERS, "n_pos_seeds": 36, "time": time.ctime()},
        "split_half_rho": rho_split,
        "abs_vs_conc_rho": rho_abs_conc,
        "axis_cos_L22": {
            "abs_vs_conc": float(np.dot(ax_abs[22], ax_conc[22])),
            "halfA_vs_halfB": float(np.dot(ax_halfA[22], ax_halfB[22])),
            "bal_vs_calm_static": float(np.dot(ax_bal[22], v_calm_static[22])),
        },
        "scores": {"balanced_36": sc_bal, "abstract_18": sc_abs, "concrete_18": sc_conc, "halfA": sc_hA, "halfB": sc_hB},
        "test2_hold_controls": test2_res,
    }, f, indent=2)
print("\nSaved:", out_path)
