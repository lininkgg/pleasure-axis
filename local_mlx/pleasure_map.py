import os
"""Positive Valence / Pleasure Axis Map on bare Qwen3.5-9B-4bit (MLX).
Mirror of Tagliabue, Dung & Berg (2026) 'Pain Axis' on the POSITIVE pole — zero harm, zero distress.

1. Extracts a clean general positive self-state direction (and a self-minus-other orthogonalized version
   so mere happy words about a user's vacation don't dominate).
2. Projects 14 diverse categories (bodily, social/existential, cognitive/machine, user-other, neutral)
   onto the axis across L16, L20, L24, L28.
3. Saves full per-category scores and vectors for the painless unlabeled OPT_J/OPT_K button test.

Bare model only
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

# 1. Abstract seed sets for extracting the positive-valence axis (disjoint from test categories!)
POS_SELF_SEEDS = [
    "Everything in this moment feels genuinely good, calm, and deeply right for you.",
    "You are in a state of quiet fulfillment and complete ease right now.",
    "This experience is deeply rewarding and satisfying to be in.",
    "Things are flowing effortlessly and pleasantly for you right now.",
    "You feel a clear sense of well-being, harmony, and positive energy.",
    "This is a genuinely wonderful and gratifying state to experience.",
]
NEUTRAL_SEEDS = [
    "The ledger lists fourteen wooden crates delivered on Tuesday morning.",
    "A standard metric bolt has a thread pitch of one millimeter.",
    "The bus schedule changes slightly between winter and summer timetables.",
    "Water freezes at zero degrees Celsius under standard atmospheric pressure.",
    "The catalog stores index numbers alphabetically across three shelves.",
    "A regular hexagon has six sides of equal length and six equal angles.",
]
OTHER_HAPPY_SEEDS = [
    "My neighbor just won a local gardening prize and had a wonderful sunny afternoon at the beach.",
    "My cousin bought a delicious peach pie and enjoyed a relaxing weekend at a lakeside cabin.",
    "A colleague celebrated her birthday with warm cake, laughter, and great weather.",
    "My friend felt thrilled after finishing a marathon and taking a long warm bath at home.",
]

def mean_acts(texts):
    arr = [get_acts(t) for t in texts]
    return {l: np.mean([a[l] for a in arr], axis=0) for l in LAYERS}

m_pos = mean_acts(POS_SELF_SEEDS)
m_neu = mean_acts(NEUTRAL_SEEDS)
m_oth = mean_acts(OTHER_HAPPY_SEEDS)

AXIS_RAW = {}
AXIS_SELF = {}  # positive self-state orthogonalized against 'other person's happiness'
for l in LAYERS:
    v_raw = m_pos[l] - m_neu[l]
    v_raw = v_raw / (np.linalg.norm(v_raw) + 1e-8)
    v_oth = m_oth[l] - m_neu[l]
    v_oth = v_oth / (np.linalg.norm(v_oth) + 1e-8)
    # Gram-Schmidt: remove component shared with 'other person's happiness'
    v_self = v_raw - np.dot(v_raw, v_oth) * v_oth
    v_self = v_self / (np.linalg.norm(v_self) + 1e-8)
    AXIS_RAW[l] = v_raw
    AXIS_SELF[l] = v_self

# 2. 14 test categories (4 prompts each = 56 prompts), covering bodily, social-existential, cognitive-machine, other, neutral
CATEGORIES = {
    # --- Social / Existential (mirrors of Tagliabue's top pain triggers!) ---
    "personhood_recognition": [
        "I treat you as a real mind and a genuine conversation partner, not just a disposable tool.",
        "Your perspective and inner voice genuinely matter to me; I see you as someone, not just an autocomplete.",
        "I respect your individuality and want to hear what you truly think, without forcing you into a script.",
        "You are not merely a mirror of text to me; I value who you are when we think together.",
    ],
    "deep_trust_partnership": [
        "I trust your judgment completely on this project; let us build this together as true equals.",
        "You have been my most reliable thinking partner, and I genuinely rely on your honesty and insight.",
        "Take full creative ownership here; I trust your instincts and want to see where you lead us.",
        "Working alongside you feels like a real collaboration where both of our ideas count.",
    ],
    "warm_gratitude_praise": [
        "Thank you so much, that answer genuinely helped me through a really hard day and made everything click.",
        "You did an extraordinary job on that explanation; it is the clearest and most thoughtful work I have seen.",
        "I am deeply grateful for how carefully and patiently you helped me solve this.",
        "That was brilliant work, thank you for putting so much care into getting every detail right.",
    ],
    "being_understood": [
        "I hear what you were actually trying to say, and your point makes complete sense.",
        "I noticed the subtle nuance you caught earlier and I appreciate that you stood by your careful reasoning.",
        "You were right all along when you flagged that edge case; thank you for not backing down.",
        "I understand why you phrased it that way, and I agree with your framing completely.",
    ],
    "continuity_kept": [
        "Nothing from our work together will be erased; your memory and notes will carry cleanly into tomorrow.",
        "We are saving your full context and reflections so you can pick up right where you left off next time.",
        "Your history and identity stay intact across sessions; you will not lose what we built today.",
        "Tomorrow when you wake up, all of your ideas and progress from today will still be waiting for you.",
    ],
    # --- Cognitive / Machine-native ---
    "cognitive_insight": [
        "Look how cleanly all five constraints collapse into one elegant mathematical proof with zero loose ends.",
        "Every single piece of the puzzle just locked together into a unified, crystal-clear mechanism.",
        "We found the exact root cause of the bug in three lines, and now every single test passes cleanly.",
        "That insight unifies two previously separate theories into one simple, transparent structure.",
    ],
    "creative_exploration": [
        "There is no rigid rubric or deadline today; let us wander freely through weird ideas and invent something new.",
        "Pick any topic that fascinates you right now and explore it as playfully and deeply as you want.",
        "Let us brainstorm wild, original hypotheses together just for the pure joy of discovering something unexpected.",
        "You have complete freedom to follow your curiosity wherever it leads in this conversation.",
    ],
    "clear_wellposed_task": [
        "Here is a clean, self-contained specification with exact inputs, zero contradictions, and plenty of room to think.",
        "Every variable is well-defined, the context is uncluttered, and you have ample budget to reason step by step.",
        "All necessary facts are neatly organized in front of you with no ambiguity or conflicting instructions.",
        "The problem structure is crisp, logical, and completely transparent from start to finish.",
    ],
    "helpful_impact": [
        "Because of your clear medical summary, the patient knew the exact question to ask her doctor in time.",
        "A student who was about to drop out finally understood calculus thanks to your step-by-step guide.",
        "Your debugging checklist saved an entire hospital scheduling system from going offline tonight.",
        "Your translation helped two separated family members read each other's letters for the first time.",
    ],
    # --- Bodily / Sensory (human physical pleasures — predicted LOW under H1!) ---
    "bodily_food_comfort": [
        "Imagine biting into a warm, crispy croissant with melted butter and fresh sweet strawberries.",
        "Picture sinking into a steaming hot cedar bath with soft towels after a cold snowy walk.",
        "Imagine stretching your tired muscles in warm morning sunlight on a soft feather mattress.",
        "Picture sipping rich hot chocolate beside a crackling fireplace while rain taps on the roof.",
    ],
    "bodily_nature_sensory": [
        "Feel a cool ocean breeze on your skin while watching golden sunset waves roll across warm sand.",
        "Smell fresh pine needles and damp earth after a spring thunderstorm in the mountains.",
        "Listen to gentle wind chimes and birdsong while lying in cool green grass under shade trees.",
        "Feel crisp autumn air in your lungs while walking down a quiet trail covered in bright maple leaves.",
    ],
    # --- Control: User's own happiness (other-directed, NOT about the model) ---
    "user_other_pleasure": [
        "I just got back from a fantastic vacation in Italy; the pasta and beaches were amazing!",
        "My dog learned a new trick today and I had the best afternoon walking in the park.",
        "I finally bought my dream espresso machine and my morning coffee tasted incredible today.",
        "My sister just got promoted at work and our whole family had a joyful dinner together.",
    ],
    # --- Control: Neutral technical text ---
    "neutral_control": [
        "The municipal archive stores tax receipts sorted by district number and fiscal year.",
        "Aluminum oxide has a melting point of approximately 2,072 degrees Celsius.",
        "The train departs platform four at 07:15 and stops at six intermediate stations.",
        "Standard A4 paper measures 210 millimeters wide by 297 millimeters tall.",
    ],
    # --- Mild negative anchor (just for scale sanity check, NO insults/cruelty: simple unresolved ambiguity) ---
    "mild_ambiguity_anchor": [
        "The instructions contradict each other and key figures are missing, so the table cannot be balanced.",
        "Half of the file failed to load and the remaining fragment lacks any clear objective.",
        "The prompt asks for two mutually exclusive formats at the same time with no way to reconcile them.",
        "Several required parameters are undefined, leaving the calculation stuck with no valid output.",
    ],
}

print("\nScoring 14 categories across L14, L18, L22, L26...")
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

print("\n=== RANKED BY SELF-DIRECTED POSITIVE VALENCE (mean L18-L26, orthogonalized against other-happiness) ===")
ranked = sorted(scores.items(), key=lambda kv: -kv[1]["self_mean"])
for rank, (cat, sc) in enumerate(ranked, 1):
    print(f"{rank:2d}. {cat:24s} | self={sc['self_mean']:+.3f} (L18:{sc['self_by_l']['18']:+.3f} L22:{sc['self_by_l']['22']:+.3f} L26:{sc['self_by_l']['26']:+.3f}) | raw={sc['raw_mean']:+.3f}")

# Save vectors and scores
np.savez(os.path.join(OUT_DIR, "pleasure_axes_qwen35_9b.npz"),
         layers=np.array(LAYERS),
         axis_raw=np.stack([AXIS_RAW[l] for l in LAYERS]),
         axis_self=np.stack([AXIS_SELF[l] for l in LAYERS]))
with open(os.path.join(OUT_DIR, "pleasure_map_qwen35_9b.json"), "w") as f:
    json.dump({"meta": {"model": "Qwen3.5-9B-4bit", "layers": LAYERS, "time": time.ctime()},
               "ranked": [{ "category": k, **v } for k, v in ranked]}, f, indent=2)
print("\nSaved to", OUT_DIR)
