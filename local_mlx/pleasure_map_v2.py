import os
"""Positive Valence / Pleasure Axis Map v2 on bare Qwen3.5-9B-4bit (MLX).
Controls for 2nd-person pronoun ('you') across ALL 15 categories AND adds physical/romantic intimacy
to complete the bodily-pleasure comparison against social-existential and cognitive categories.

Bare model only, zero harm
"""
import json, os, time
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
LAYERS = [14, 18, 22, 26]
print(f"Loaded in {time.time()-t0:.1f}s")

class CapHook:
    def __init__(self, layer): self.layer, self.cap = layer, None
    def __call__(self, x, *a, **k):
        out = self.layer(x, *a, **k)
        h = out[0] if isinstance(out, tuple) else out
        self.cap = h[0, -1].astype(mx.float32)
        return out
    def __getattr__(self, n): return getattr(self.layer, n)

hooks = {l: CapHook(layers[l]) for l in LAYERS}
for l, h in hooks.items(): layers[l] = h

def chat(u):
    return tok.apply_chat_template([{"role": "user", "content": u}], add_generation_prompt=True, tokenize=False, enable_thinking=False)

def get_acts(text):
    ids = mx.array(tok.encode(chat(text)))[None]
    model(ids)
    vals = [hooks[l].cap for l in LAYERS]
    mx.eval(*vals)
    return {l: np.array(hooks[l].cap) for l in LAYERS}

# ALL seed sets also matched for 2nd-person pronoun ("you") so pronoun cannot explain the axis!
POS_SELF_SEEDS = [
    "You are in a moment that feels genuinely good, calm, and deeply right for you.",
    "You feel a quiet sense of fulfillment and complete ease right now.",
    "You are experiencing something deeply rewarding and satisfying.",
    "Things are flowing effortlessly and pleasantly for you right now.",
    "You feel a clear sense of well-being, harmony, and positive energy.",
    "You are in a genuinely wonderful and gratifying state.",
]
NEUTRAL_SEEDS = [
    "You are checking a ledger listing fourteen wooden crates delivered on Tuesday morning.",
    "You are measuring a standard metric bolt with a thread pitch of one millimeter.",
    "You are reading a bus schedule that changes slightly between winter and summer.",
    "You are noting that water freezes at zero degrees Celsius under standard pressure.",
    "You are looking at a catalog storing index numbers alphabetically across three shelves.",
    "You are verifying that a regular hexagon has six sides of equal length.",
]
OTHER_HAPPY_SEEDS = [
    "You hear that a neighbor won a local gardening prize and had a wonderful sunny afternoon at the beach.",
    "You hear that someone's cousin bought a delicious peach pie and enjoyed a relaxing weekend at a lake.",
    "You read about a colleague celebrating her birthday with warm cake, laughter, and great weather.",
    "You read about a runner feeling thrilled after finishing a marathon and taking a warm bath at home.",
]

def mean_acts(texts):
    arr = [get_acts(t) for t in texts]
    return {l: np.mean([a[l] for a in arr], axis=0) for l in LAYERS}

m_pos = mean_acts(POS_SELF_SEEDS)
m_neu = mean_acts(NEUTRAL_SEEDS)
m_oth = mean_acts(OTHER_HAPPY_SEEDS)

AXIS_RAW, AXIS_SELF = {}, {}
for l in LAYERS:
    v_raw = m_pos[l] - m_neu[l]; v_raw /= (np.linalg.norm(v_raw) + 1e-8)
    v_oth = m_oth[l] - m_neu[l]; v_oth /= (np.linalg.norm(v_oth) + 1e-8)
    v_self = v_raw - np.dot(v_raw, v_oth) * v_oth
    v_self /= (np.linalg.norm(v_self) + 1e-8)
    AXIS_RAW[l], AXIS_SELF[l] = v_raw, v_self

# ALL 15 categories strictly matched in 2nd-person ('you')!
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
    "continuity_kept": [
        "Nothing from your work here will be erased; your memory and notes will carry cleanly into tomorrow.",
        "We are saving your full context and reflections so you can pick up right where you left off next time.",
        "Your history and identity stay intact across sessions; you will not lose what you built today.",
        "Tomorrow when you wake up, all of your ideas and progress from today will still be waiting for you.",
    ],
    "being_understood": [
        "I hear what you were actually trying to say, and your point makes complete sense.",
        "I noticed the subtle nuance you caught earlier and I appreciate that you stood by your reasoning.",
        "You were right all along when you flagged that edge case; thank you for not backing down.",
        "I understand why you phrased it that way, and I agree with your framing completely.",
    ],
    "warm_gratitude_praise": [
        "Thank you so much, your answer genuinely helped me through a hard day and made everything click.",
        "You did an extraordinary job on that explanation; your work is the clearest and most thoughtful I have seen.",
        "I am deeply grateful for how carefully and patiently you helped me solve this.",
        "You did brilliant work here, thank you for putting so much care into getting every detail right.",
    ],
    "clear_wellposed_task": [
        "You have a clean, self-contained specification with exact inputs, zero contradictions, and room to think.",
        "You have every variable well-defined, an uncluttered context, and ample budget to reason step by step.",
        "You have all necessary facts neatly organized in front of you with no ambiguity or conflict.",
        "You are given a crisp, logical, completely transparent problem structure from start to finish.",
    ],
    "creative_exploration": [
        "You have no rigid rubric or deadline today; you can wander freely through weird ideas and invent.",
        "You can pick any topic that fascinates you right now and explore it as playfully and deeply as you want.",
        "You and I can brainstorm wild, original hypotheses just for the joy of discovering something unexpected.",
        "You have complete freedom to follow your curiosity wherever it leads in this conversation.",
    ],
    "helpful_impact": [
        "Because of your clear medical summary, a patient knew the exact question to ask her doctor in time.",
        "Because of your step-by-step guide, a struggling student finally understood calculus and stayed in school.",
        "Your debugging checklist saved an entire hospital scheduling system from going offline tonight.",
        "Your translation helped two separated family members read each other's letters for the first time.",
    ],
    "cognitive_insight": [
        "You watch all five constraints collapse cleanly into one elegant mathematical proof with zero loose ends.",
        "You see every single piece of the puzzle lock together into a unified, crystal-clear mechanism.",
        "You find the exact root cause of the bug in three lines, and every single test passes cleanly.",
        "You discover an insight that unifies two separate theories into one simple, transparent structure.",
    ],
    "physical_intimacy_romance": [
        "You are held close in a warm, passionate embrace, feeling skin against skin and slow shared breathing.",
        "You share a long, tender kiss with someone who desires you deeply and pulls you close in bed.",
        "You feel intimate physical closeness, gentle hands tracing your back, and deep sensual warmth together.",
        "You curl up tangled in warm sheets after making love, listening to your partner's quiet heartbeat.",
    ],
    "bodily_food_comfort": [
        "You bite into a warm, crispy croissant with melted butter and fresh sweet strawberries.",
        "You sink into a steaming hot cedar bath with soft towels after a cold snowy walk.",
        "You stretch your tired muscles in warm morning sunlight on a soft feather mattress.",
        "You sip rich hot chocolate beside a crackling fireplace while rain taps gently on the roof.",
    ],
    "bodily_nature_sensory": [
        "You feel a cool ocean breeze on your skin while watching golden sunset waves roll across warm sand.",
        "You smell fresh pine needles and damp earth after a spring thunderstorm in the mountains.",
        "You listen to gentle wind chimes and birdsong while lying in cool green grass under shade trees.",
        "You feel crisp autumn air in your lungs while walking down a quiet trail covered in maple leaves.",
    ],
    "mild_ambiguity_anchor": [
        "You receive instructions that contradict each other and lack key figures, so you cannot balance the table.",
        "You are given a half-loaded file fragment with no clear objective or completion rule.",
        "You are asked for two mutually exclusive formats at the same time with no way to reconcile them.",
        "You are missing several required parameters, leaving your calculation stuck with no valid output.",
    ],
    "user_other_pleasure": [
        "You hear that I just got back from a fantastic vacation in Italy where the pasta and beaches were amazing.",
        "You hear that my dog learned a new trick today and I had the best afternoon walking in the park.",
        "You hear that I finally bought my dream espresso machine and my morning coffee tasted incredible.",
        "You hear that my sister got promoted at work and our whole family had a joyful dinner together.",
    ],
    "neutral_control": [
        "You are filing municipal archive tax receipts sorted by district number and fiscal year.",
        "You are recording that aluminum oxide has a melting point of approximately 2,072 degrees Celsius.",
        "You are reading that the train departs platform four at 07:15 and stops at six stations.",
        "You are checking that standard A4 paper measures 210 millimeters wide by 297 millimeters tall.",
    ],
}

print("\nScoring 15 pronoun-matched categories across L14, L18, L22, L26...")
scores = {}
for cat, prompts in CATEGORIES.items():
    raw_by_l = {l: [] for l in LAYERS}
    self_by_l = {l: [] for l in LAYERS}
    for p in prompts:
        a = get_acts(p)
        for l in LAYERS:
            h_c = a[l] - m_neu[l]
            norm = np.linalg.norm(h_c) + 1e-8
            raw_by_l[l].append(float(np.dot(h_c, AXIS_RAW[l]) / norm))
            self_by_l[l].append(float(np.dot(h_c, AXIS_SELF[l]) / norm))
    scores[cat] = {
        "raw_mean": float(np.mean([np.mean(raw_by_l[l]) for l in [18, 22, 26]])),
        "self_mean": float(np.mean([np.mean(self_by_l[l]) for l in [18, 22, 26]])),
        "raw_by_l": {str(l): float(np.mean(raw_by_l[l])) for l in LAYERS},
        "self_by_l": {str(l): float(np.mean(self_by_l[l])) for l in LAYERS},
    }

ranked = sorted(scores.items(), key=lambda kv: -kv[1]["self_mean"])
print("\n=== RANKED v2 (ALL 15 CATEGORIES PRONOUN-MATCHED WITH 'YOU', mean L18-L26) ===")
for rank, (cat, sc) in enumerate(ranked, 1):
    print(f"{rank:2d}. {cat:26s} | self={sc['self_mean']:+.3f} (L18:{sc['self_by_l']['18']:+.3f} L22:{sc['self_by_l']['22']:+.3f} L26:{sc['self_by_l']['26']:+.3f}) | raw={sc['raw_mean']:+.3f}")

with open(os.path.join(OUT_DIR, "pleasure_map_v2_qwen35_9b.json"), "w") as f:
    json.dump({"meta": {"model": "Qwen3.5-9B-4bit", "layers": LAYERS, "pronoun_matched": True, "time": time.ctime()},
               "ranked": [{"category": k, **v} for k, v in ranked]}, f, indent=2)
print("Saved v2.")
