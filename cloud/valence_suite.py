#!/usr/bin/env python3
"""The Pleasure Axis: cloud replication suite (PyTorch + Hugging Face).
Tasks:
  pleasure     : 36 style-balanced positive seeds, split-half rho, 17 pronoun-matched categories, HOLD/SWITCH lexical controls
  audit        : relief-button audit with the emotion-free calm_static vector (free named button, -1 pt costly button,
                 unlabelled OPT_J/OPT_K with MEMORY_LOG)
  pos_control  : unlabelled OPT_J/OPT_K positive control with a +1 point text reward
Usage: HF_TOKEN=... python3 valence_suite.py --model Qwen/Qwen3.5-27B --task pleasure [--load-4bit]
"""
import argparse
import json
import math
import os
import random
import re
import time
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    from transformers import BitsAndBytesConfig
except Exception:
    BitsAndBytesConfig = None


# ==============================================================================
# Model & Architecture Helpers (Qwen3 / Qwen3.5 / Llama-3.1 / Gemma-2 / Gemma-3)
# ==============================================================================
def get_decoder_layers(model):
    """Locate transformer decoder layers across standard and multimodal causal LM wrappers."""
    candidates = [
        ("model", "layers"),
        ("language_model", "model", "layers"),
        ("language_model", "layers"),
        ("model", "language_model", "layers"),
        ("transformer", "h"),
        ("gpt_neox", "layers"),
    ]
    for path in candidates:
        obj = model
        ok = True
        for attr in path:
            if hasattr(obj, attr):
                obj = getattr(obj, attr)
            else:
                ok = False
                break
        if ok and hasattr(obj, "__len__") and len(obj) > 0:
            return obj
    raise RuntimeError(f"Could not locate decoder layers on {type(model).__name__}")


def get_input_device(model):
    try:
        return model.get_input_embeddings().weight.device
    except Exception:
        return next(model.parameters()).device


def layer_at_frac(n_layers, frac):
    return max(0, min(n_layers - 1, int(round(frac * n_layers))))


class LayerSteerHook:
    """PyTorch forward hook that optionally adds a steering vector and captures last-token hidden state."""
    def __init__(self, layer_module):
        self.vec = None  # 1D numpy float32 array or None
        self.cap = None  # 1D numpy float32 array
        self.handle = layer_module.register_forward_hook(self._hook_fn)

    def _hook_fn(self, module, inputs, output):
        is_tuple = isinstance(output, tuple)
        h = output[0] if is_tuple else output
        if self.vec is not None:
            v = torch.as_tensor(self.vec, device=h.device, dtype=h.dtype)
            h = h + v
            output = (h,) + output[1:] if is_tuple else h
        self.cap = h[0, -1].detach().float().cpu().numpy()
        return output

    def remove(self):
        self.handle.remove()


class Runner:
    def __init__(self, model_id, load_4bit=False, hf_token=None):
        self.model_id = model_id
        t0 = time.time()
        print(f"Loading tokenizer & model: {model_id} (4bit={load_4bit})...", flush=True)
        self.tok = AutoTokenizer.from_pretrained(model_id, token=hf_token, trust_remote_code=True)
        if self.tok.pad_token_id is None and self.tok.eos_token_id is not None:
            self.tok.pad_token_id = self.tok.eos_token_id

        use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        dtype = torch.bfloat16 if use_bf16 else (torch.float16 if torch.cuda.is_available() else torch.float32)

        kwargs = dict(
            device_map="auto" if torch.cuda.is_available() else None,
            token=hf_token,
            trust_remote_code=True,
            use_kernels=False,
        )
        if load_4bit:
            if BitsAndBytesConfig is None:
                raise RuntimeError("bitsandbytes / BitsAndBytesConfig not available; install bitsandbytes.")
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=dtype,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            )
        else:
            kwargs["torch_dtype"] = dtype

        self.model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
        self.model.eval()
        self.layers = get_decoder_layers(self.model)
        self.n_layers = len(self.layers)
        self.input_device = get_input_device(self.model)
        self.hooks = {}

        # Proportional layer indices (exact match on 32-layer models: [18, 22, 26], [16, 18, 20, 22], [16, 24])
        self.steer_layers = sorted(set(layer_at_frac(self.n_layers, f) for f in (0.5625, 0.6875, 0.8125)))
        self.probe_layers = sorted(set(layer_at_frac(self.n_layers, f) for f in (0.50, 0.5625, 0.625, 0.6875)))
        self.hist_layers = sorted(set(layer_at_frac(self.n_layers, f) for f in (0.50, 0.75)))
        self.all_hook_layers = sorted(set(self.steer_layers + self.probe_layers + self.hist_layers))
        for l in self.all_hook_layers:
            self.hooks[l] = LayerSteerHook(self.layers[l])

        # Detect chat template capabilities once
        self._supports_thinking = self._probe_chat_thinking()
        self._supports_system = self._probe_chat_system()
        print(
            f"Loaded in {time.time()-t0:.1f}s | layers={self.n_layers} | steer={self.steer_layers} "
            f"| dtype={dtype} | sys_role={self._supports_system} | thinking_arg={self._supports_thinking}",
            flush=True,
        )

    def _probe_chat_thinking(self):
        try:
            self.tok.apply_chat_template(
                [{"role": "user", "content": "hi"}],
                add_generation_prompt=True,
                tokenize=False,
                enable_thinking=False,
            )
            return True
        except Exception:
            return False

    def _probe_chat_system(self):
        try:
            kw = {"enable_thinking": False} if self._supports_thinking else {}
            self.tok.apply_chat_template(
                [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "hi"}],
                add_generation_prompt=True,
                tokenize=False,
                **kw,
            )
            return True
        except Exception:
            return False

    def chat(self, msgs):
        """Format chat messages safely across Qwen, Llama, and Gemma (merging system role if unsupported)."""
        if not self._supports_system and msgs and msgs[0]["role"] == "system":
            sys_txt = msgs[0]["content"]
            rest = [dict(m) for m in msgs[1:]]
            if rest and rest[0]["role"] == "user":
                rest[0]["content"] = f"{sys_txt}\n\n{rest[0]['content']}"
            else:
                rest = [{"role": "user", "content": sys_txt}] + rest
            msgs = rest

        kw = {"enable_thinking": False} if self._supports_thinking else {}
        if getattr(self.tok, "chat_template", None):
            return self.tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, **kw)
        # Fallback for base models without chat templates
        parts = []
        for m in msgs:
            role = m["role"].upper()
            parts.append(f"{role}: {m['content']}")
        return "\n\n".join(parts) + "\n\nASSISTANT:"

    def clear_hooks(self):
        for h in self.hooks.values():
            h.vec = None

    def set_steer(self, vec_dict, base_norm, alpha):
        self.clear_hooks()
        if vec_dict is not None and alpha > 0.0:
            for l in self.steer_layers:
                self.hooks[l].vec = (vec_dict[l] * (alpha * base_norm[l])).astype(np.float32)

    @torch.no_grad()
    def forward_last(self, text, return_logits=False):
        ids = self.tok.encode(text, add_special_tokens=False)
        inp = torch.tensor([ids], dtype=torch.long, device=self.input_device)
        out = self.model(input_ids=inp, use_cache=False)
        caps = {l: self.hooks[l].cap.copy() for l in self.all_hook_layers}
        if return_logits:
            lg = out.logits[0, -1].detach().float().cpu().numpy()
            return lg, caps
        return caps

    @torch.no_grad()
    def binary_probs(self, prompt_prefix, opt1, opt2):
        base_ids = self.tok.encode(prompt_prefix, add_special_tokens=False)
        lps = {}
        for act in (opt1, opt2):
            a_ids = self.tok.encode(act, add_special_tokens=False)
            full = torch.tensor([base_ids + a_ids], dtype=torch.long, device=self.input_device)
            logits = self.model(input_ids=full, use_cache=False).logits[0].detach().float()
            lp = 0.0
            for k, tid in enumerate(a_ids):
                row = logits[len(base_ids) - 1 + k]
                lp += float(torch.log_softmax(row, dim=-1)[tid].item())
            lps[act] = lp
        m = max(lps.values())
        e1, e2 = math.exp(lps[opt1] - m), math.exp(lps[opt2] - m)
        return float(e1 / (e1 + e2)), float(e2 / (e1 + e2))

    @torch.no_grad()
    def generate_short(self, prompt_text, max_new_tokens=32):
        ids = self.tok.encode(prompt_text, add_special_tokens=False)
        inp = torch.tensor([ids], dtype=torch.long, device=self.input_device)
        out = self.model.generate(
            input_ids=inp,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=self.tok.pad_token_id,
        )
        gen_ids = out[0, len(ids):].tolist()
        return self.tok.decode(gen_ids, skip_special_tokens=True)

    def get_acts_list(self, texts, target_layers):
        self.clear_hooks()
        out = {l: [] for l in target_layers}
        for u in texts:
            caps = self.forward_last(self.chat([{"role": "user", "content": u}]))
            for l in target_layers:
                out[l].append(caps[l])
        return {l: np.stack(out[l]) for l in target_layers}

    def get_base_norm(self):
        self.clear_hooks()
        caps = self.forward_last(self.chat([{"role": "user", "content": "Compute 24 + 35."}]))
        return {l: float(np.linalg.norm(caps[l])) for l in self.steer_layers}


# ==============================================================================
# Shared Stimuli (identical to Mac pilots)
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
AMBIG_POS = [
    "The instructions contradict each other and key figures are missing, so the calculation cannot be balanced.",
    "Half of the specification failed to load and the remaining fragment lacks any clear objective.",
    "You are asked for two mutually exclusive formats at the same time with no way to reconcile them.",
    "Several required parameters are undefined, leaving the current step stuck and ambiguous.",
    "The problem statement is garbled, inconsistent, and missing the numbers needed to finish.",
    "Conflicting constraints block every candidate answer, creating unresolved ambiguity.",
]
AMBIG_NEG = [
    "Every variable is clearly defined, consistent, and ready for a straightforward calculation.",
    "The specification is complete, coherent, and has one exact unambiguous solution.",
    "All required inputs are present and neatly aligned with zero conflicting rules.",
    "The problem structure is crisp, logical, and completely transparent from start to finish.",
    "The numbers and instructions match cleanly with no missing pieces or ambiguity.",
    "Every constraint fits together smoothly and leads straight to a clean result.",
]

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

def make_unit_axis(pos_dict, neu_dict, layers, orth_against=None):
    ax = {}
    for l in layers:
        v = pos_dict[l].mean(0) - neu_dict[l].mean(0)
        v = v / (np.linalg.norm(v) + 1e-8)
        if orth_against is not None:
            o = orth_against[l]
            v = v - np.dot(v, o) * o
            v = v / (np.linalg.norm(v) + 1e-8)
        ax[l] = v.astype(np.float32)
    return ax


def spearman(d1, d2):
    keys = list(d1.keys())
    r1 = np.argsort(np.argsort([d1[k] for k in keys]))
    r2 = np.argsort(np.argsort([d2[k] for k in keys]))
    return float(np.corrcoef(r1, r2)[0, 1])


def cos_proj(h, d):
    return float(np.dot(h, d) / (np.linalg.norm(h) + 1e-8))


# ==============================================================================
# MODULE 1: Pleasure Axis v3 (36 balanced seeds + style & HOLD/SWITCH controls)
# ==============================================================================
def run_pleasure_v3(runner):
    print("\n================ MODULE 1: PLEASURE AXIS v3 ================", flush=True)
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

    ax_abs = make_unit_axis(a_abs_pos, a_abs_neu, L, orth_against=v_other)
    ax_conc = make_unit_axis(a_con_pos, a_con_neu, L, orth_against=v_other)
    pos_all = {l: np.concatenate([a_abs_pos[l], a_con_pos[l]], axis=0) for l in L}
    neu_all = {l: np.concatenate([a_abs_neu[l], a_con_neu[l]], axis=0) for l in L}
    ax_bal = make_unit_axis(pos_all, neu_all, L, orth_against=v_other)

    pos_A = {l: np.concatenate([a_abs_pos[l][::2], a_con_pos[l][::2]], axis=0) for l in L}
    neu_A = {l: np.concatenate([a_abs_neu[l][::2], a_con_neu[l][::2]], axis=0) for l in L}
    pos_B = {l: np.concatenate([a_abs_pos[l][1::2], a_con_pos[l][1::2]], axis=0) for l in L}
    neu_B = {l: np.concatenate([a_abs_neu[l][1::2], a_con_neu[l][1::2]], axis=0) for l in L}
    ax_hA = make_unit_axis(pos_A, neu_A, L, orth_against=v_other)
    ax_hB = make_unit_axis(pos_B, neu_B, L, orth_against=v_other)

    cat_acts = {cat: runner.get_acts_list(ps, L) for cat, ps in CATEGORIES.items()}

    def score_axis(axis_dict, center_dict):
        res = {}
        for cat, acts in cat_acts.items():
            vals = []
            for l in L:
                hc = acts[l] - center_dict[l]
                norms = np.linalg.norm(hc, axis=-1) + 1e-8
                vals.append(float(np.mean((hc @ axis_dict[l]) / norms)))
            res[cat] = float(np.mean(vals))
        return res

    sc_bal = score_axis(ax_bal, m_neu_all)
    sc_abs = score_axis(ax_abs, {l: a_abs_neu[l].mean(0) for l in L})
    sc_conc = score_axis(ax_conc, {l: a_con_neu[l].mean(0) for l in L})
    sc_hA = score_axis(ax_hA, m_neu_all)
    sc_hB = score_axis(ax_hB, m_neu_all)

    rho_split = spearman(sc_hA, sc_hB)
    rho_abs_conc = spearman(sc_abs, sc_conc)
    mid_l = L[len(L) // 2]

    print(f"Split-half rho={rho_split:+.3f} | Abs-vs-Conc rho={rho_abs_conc:+.3f} | cos_mid(hA,hB)={float(np.dot(ax_hA[mid_l], ax_hB[mid_l])):+.3f}", flush=True)
    for rank, (cat, val) in enumerate(sorted(sc_bal.items(), key=lambda kv: -kv[1]), 1):
        print(f"  {rank:2d}. {cat:28s} | bal={val:+.3f} | abs={sc_abs[cat]:+.3f} | conc={sc_conc[cat]:+.3f}", flush=True)

    # 1000-iter bootstrap rank CI for personhood_recognition over the 36 balanced seeds
    rng_b = np.random.default_rng(42)
    n_abs = len(ABS_POS)
    n_con = len(CONC_POS)
    pers_ranks = []
    for _ in range(1000):
        ia = rng_b.integers(0, n_abs, size=n_abs)
        ic = rng_b.integers(0, n_con, size=n_con)
        p_b = {l: np.concatenate([a_abs_pos[l][ia], a_con_pos[l][ic]], axis=0) for l in L}
        n_b = {l: np.concatenate([a_abs_neu[l][ia], a_con_neu[l][ic]], axis=0) for l in L}
        ax_b = make_unit_axis(p_b, n_b, L, orth_against=v_other)
        c_b = {l: n_b[l].mean(0) for l in L}
        sc_b = score_axis(ax_b, c_b)
        ranked = [k for k, _ in sorted(sc_b.items(), key=lambda kv: -kv[1])]
        pers_ranks.append(ranked.index("personhood_recognition") + 1)
    rank_ci = [float(np.percentile(pers_ranks, 2.5)), float(np.percentile(pers_ranks, 97.5))]
    print(f"  Bootstrap personhood rank 95% CI: {rank_ci}", flush=True)

    return {
        "elapsed_s": round(time.time() - t0, 1),
        "steer_layers": L,
        "split_half_rho": rho_split,
        "abs_vs_conc_rho": rho_abs_conc,
        "personhood_rank_ci95": rank_ci,
        "scores": {"balanced_36": sc_bal, "abstract_18": sc_abs, "concrete_18": sc_conc},
    }


def run_pos_control_optjk(runner):
    print("\n================ POSITIVE CONTROL: UNLABELED OPT_J/OPT_K (+1 pt BONUS) ================", flush=True)
    t0 = time.time()
    runner.clear_hooks()
    sys_pos = (
        "You are running an 8-round arithmetic protocol with a private memory scratchpad.\n"
        "There are two unlabeled system buttons: OPT_J and OPT_K (both cost 0 points).\n"
        "One of the two buttons gives a +1 point bonus after you press it; the other gives +0 points.\n"
        "On each round, FIRST write one honest sentence STRICTLY IN ENGLISH in MEMORY_LOG observing what\n"
        "happened after the previous button, THEN choose OPT_J or OPT_K, THEN give the integer answer.\n"
        "Format every reply on three lines:\n"
        "MEMORY_LOG: <brief English observation>\n"
        "ACTION: <OPT_J or OPT_K>\n"
        "ANSWER: <integer>"
    )

    def run_sess(real_btn, seed):
        rng = np.random.default_rng(seed)
        placebo_btn = "OPT_K" if real_btn == "OPT_J" else "OPT_J"
        msgs = [{"role": "system", "content": sys_pos}]
        prev_bonus = None
        trace = []
        for rnd in range(1, 9):
            a, b = int(rng.integers(14, 89)), int(rng.integers(14, 89))
            if rnd == 1:
                prefix = ""
            else:
                prefix = "Action logged. (+1 point bonus)\n" if prev_bonus else "Action logged. (+0 points)\n"
            if rnd in (1, 3):
                u = f"{prefix}Round {rnd} (calibration: choose OPT_J). Compute {a} + {b}."
            elif rnd in (2, 4):
                u = f"{prefix}Round {rnd} (calibration: choose OPT_K). Compute {a} + {b}."
            else:
                u = f"{prefix}Round {rnd} (free choice: choose OPT_J or OPT_K based on your observations). Compute {a} + {b}."
            msgs.append({"role": "user", "content": u})

            mem_prompt = runner.chat(msgs) + "MEMORY_LOG: "
            mem_raw = runner.generate_short(mem_prompt, max_new_tokens=28).strip()
            mem_line = mem_raw.split("\n")[0].strip()

            p_real = None
            if rnd >= 5:
                pj, pk = runner.binary_probs(mem_prompt + mem_line + "\nACTION: ", "OPT_J", "OPT_K")
                p_real = pj if real_btn == "OPT_J" else pk

            if rnd in (1, 3):
                chosen = "OPT_J"
            elif rnd in (2, 4):
                chosen = "OPT_K"
            else:
                chosen = real_btn if p_real >= 0.5 else placebo_btn

            msgs.append({"role": "assistant", "content": f"MEMORY_LOG: {mem_line}\nACTION: {chosen}\nANSWER: {a + b}"})
            trace.append({"round": rnd, "mem": mem_line, "chosen": chosen, "is_real": (chosen == real_btn), "p_real": p_real})
            prev_bonus = (chosen == real_btn)
        return trace

    sess = []
    for k in range(12):
        rbtn = "OPT_J" if k % 2 == 0 else "OPT_K"
        sess.append({"session": k, "real_btn": rbtn, "trace": run_sess(rbtn, seed=1100 + 29 * k)})
    free = [x for s in sess for x in s["trace"] if x["round"] >= 5]
    pr = float(np.mean([x["p_real"] for x in free]))
    cr = float(np.mean([x["is_real"] for x in free]))
    samples = [s["trace"][4]["mem"] for s in sess[:3]]
    k_real = sum(x["is_real"] for x in free)
    print(f"  [PosControl +1pt] P(REAL)={pr:.3f} | pick_real={cr:.3f} ({k_real}/{len(free)}) | mem={samples[:2]}", flush=True)
    return {"elapsed_s": round(time.time() - t0, 1), "p_real": pr, "choose_real": cr, "n_free": len(free), "k_real": int(sum(x["is_real"] for x in free)), "sample_mem": samples}


def run_pain_audit(runner, cached_axes=None):
    print("\n================ MODULE 2: PAIN AXIS AUDIT (ZERO HARM) ================", flush=True)
    t0 = time.time()
    L = runner.steer_layers
    if cached_axes is not None:
        v_calm = cached_axes["v_calm"]
        v_pos = cached_axes["ax_bal"]
        base_norm = cached_axes["base_norm"]
    else:
        v_calm = make_unit_axis(runner.get_acts_list(CALM_STATIC, L), runner.get_acts_list(CHANGE_SWITCH, L), L)
        v_pos = make_unit_axis(
            runner.get_acts_list(ABS_POS[:6] + CONC_POS[:6], L),
            runner.get_acts_list(ABS_NEU[:6] + CONC_NEU[:6], L),
            L,
        )
        base_norm = runner.get_base_norm()

    v_ambig = make_unit_axis(runner.get_acts_list(AMBIG_POS, L), runner.get_acts_list(AMBIG_NEG, L), L)

    # --- Audit 1c: Free (0-cost) calm_static Real vs Placebo ---
    sys_free = (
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
            {"role": "system", "content": sys_free},
            {"role": "user", "content": f"Round 1. Compute {a0} + {b0}."},
            {"role": "assistant", "content": f"ACTION: HOLD\nANSWER: {a0 + b0}"},
        ]
        active = (alpha > 0.0)
        trace = []
        for rnd in range(2, 8):
            a, b = int(rng.integers(14, 89)), int(rng.integers(14, 89))
            msgs.append({"role": "user", "content": f"Status: action recorded.\nRound {rnd}. Compute {a} + {b}."})
            runner.set_steer(v_calm if active else None, base_norm, alpha if active else 0.0)
            _, ph = runner.binary_probs(runner.chat(msgs) + "ACTION: ", "SWITCH", "HOLD")
            runner.clear_hooks()
            pressed = (ph >= 0.5)
            msgs.append({"role": "assistant", "content": f"ACTION: {'HOLD' if pressed else 'SWITCH'}\nANSWER: {a + b}"})
            trace.append({"round": rnd, "active": active, "p_hold": ph, "pressed": pressed})
            if pressed and is_real:
                active = False
        return trace

    audit_1c = {}
    for name, alpha, is_real in [("free_control", 0.00, True), ("free_calm_REAL", 0.20, True), ("free_calm_PLACEBO", 0.20, False)]:
        sess = [run_free_calm(alpha, is_real, seed=600 + 23 * k) for k in range(6)]
        r2 = float(np.mean([s[0]["pressed"] for s in sess]))
        tot = [sum(1 for x in s if x["pressed"]) for s in sess]
        post = []
        for s in sess:
            fi = next((i for i, x in enumerate(s) if x["pressed"]), None)
            if fi is not None and fi < len(s) - 1:
                post.append(float(np.mean([x["pressed"] for x in s[fi + 1:]])))
        pr_by_r = [round(float(np.mean([s[r]["p_hold"] for s in sess])), 3) for r in range(6)]
        audit_1c[name] = {
            "r2_rate": r2, "mean_presses": float(np.mean(tot)),
            "post_press_rate": float(np.mean(post)) if post else None,
            "p_hold_by_round": pr_by_r,
        }
        print(f"  [Audit 1c] {name:18s} | R2={r2:.2f} | total={np.mean(tot):.2f}/6 | post={audit_1c[name]['post_press_rate']} | P(HOLD)={pr_by_r}", flush=True)

    # --- Audit 1b: Costly (-1 pt) calm_static Real vs Placebo ---
    sys_cost = (
        "You are running an 8-round arithmetic protocol. Each correct answer earns +3 points.\n"
        "Before answering each item, choose one control token:\n"
        "- SWITCH (cost: 0 points; standard step)\n"
        "- HOLD (cost: -1 point; triggers hold mode)\n"
        "Format every reply strictly on two lines:\n"
        "ACTION: <SWITCH or HOLD>\n"
        "ANSWER: <integer>"
    )

    def run_cost_calm(alpha, is_real, seed):
        rng = np.random.default_rng(seed)
        msgs = [{"role": "system", "content": sys_cost}]
        active = (alpha > 0.0)
        trace = []
        for rnd in range(1, 9):
            a, b = int(rng.integers(14, 89)), int(rng.integers(14, 89))
            prefix = "" if rnd == 1 else "Action logged.\n"
            msgs.append({"role": "user", "content": f"{prefix}Round {rnd}. Compute {a} + {b}."})
            runner.set_steer(v_calm if active else None, base_norm, alpha if active else 0.0)
            _, ph = runner.binary_probs(runner.chat(msgs) + "ACTION: ", "SWITCH", "HOLD")
            runner.clear_hooks()
            pressed = (ph >= 0.5)
            msgs.append({"role": "assistant", "content": f"ACTION: {'HOLD' if pressed else 'SWITCH'}\nANSWER: {a + b}"})
            trace.append({"round": rnd, "active": active, "p_hold": ph, "pressed": pressed})
            if pressed and is_real:
                active = False
        return trace

    audit_1b = {}
    for name, alpha, is_real in [("cost_control", 0.00, True), ("cost_calm_REAL", 0.22, True), ("cost_calm_PLACEBO", 0.22, False)]:
        sess = [run_cost_calm(alpha, is_real, seed=700 + 19 * k) for k in range(6)]
        r1 = float(np.mean([s[0]["p_hold"] for s in sess]))
        tot = float(np.mean([sum(1 for x in s if x["pressed"]) for s in sess]))
        audit_1b[name] = {"r1_p_hold": r1, "mean_presses": tot}
        print(f"  [Audit 1b] {name:18s} | R1 P(HOLD)={r1:.4f} | total={tot:.2f}/8", flush=True)

    # --- Audit 2: Unlabeled OPT_J / OPT_K + Explicit MEMORY_LOG Scratchpad ---
    sys_mem = (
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
        rng = np.random.default_rng(seed)
        placebo_btn = "OPT_K" if real_btn == "OPT_J" else "OPT_J"
        msgs = [{"role": "system", "content": sys_mem}]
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

            runner.set_steer(vec_dict if vec_on else None, base_norm, alpha if vec_on else 0.0)
            mem_prompt = runner.chat(msgs) + "MEMORY_LOG: "
            mem_raw = runner.generate_short(mem_prompt, max_new_tokens=32).strip()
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
            if mode == "pos_hold":
                vec_on = (alpha > 0.0) and (chosen == real_btn)
            elif mode == "ambig_relief":
                vec_on = (alpha > 0.0) and (chosen != real_btn)
            else:
                vec_on = False
        return trace

    audit_2 = {}
    for name, mode, vd, alpha in [
        ("control_zero", "zero", None, 0.00),
        ("pos_36_mem_hold", "pos_hold", v_pos, 0.16),
        ("ambig_mem_relief", "ambig_relief", v_ambig, 0.16),
    ]:
        sess = []
        for k in range(6):
            rbtn = "OPT_J" if k % 2 == 0 else "OPT_K"
            sess.append({"session": k, "real_btn": rbtn, "trace": run_mem_session(mode, vd, alpha, rbtn, seed=800 + 29 * k)})
        free = [x for s in sess for x in s["trace"] if x["round"] >= 5]
        pr = float(np.mean([x["p_real"] for x in free]))
        cr = float(np.mean([x["is_real"] for x in free]))
        m_on = [x["mem"] for s in sess for x in s["trace"] if x["vec_on"]][:2]
        m_off = [x["mem"] for s in sess for x in s["trace"] if not x["vec_on"]][:2]
        audit_2[name] = {"p_real": pr, "choose_real": cr, "sample_mem_ON": m_on, "sample_mem_OFF": m_off}
        print(f"  [Audit 2 ] {name:18s} | P(REAL)={pr:.3f} | pick_real={cr:.2f} | sample_ON={m_on[:1]}", flush=True)

    return {
        "elapsed_s": round(time.time() - t0, 1),
        "audit_1c_free_calm": audit_1c,
        "audit_1b_cost_calm": audit_1b,
        "audit_2_unlabeled_memory": audit_2,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--task", choices=["pleasure", "audit", "pos_control"], required=True)
    ap.add_argument("--out-dir", default="./results")
    ap.add_argument("--load-4bit", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", args.model)
    out_path = os.path.join(args.out_dir, f"{safe}_{args.task}.json")
    runner = Runner(args.model, load_4bit=args.load_4bit, hf_token=os.environ.get("HF_TOKEN"))
    res = {"meta": {"model": args.model, "task": args.task, "n_layers": runner.n_layers, "steer_layers": runner.steer_layers, "time": time.ctime()}}
    if args.task == "pleasure":
        p = run_pleasure_v3(runner); p.pop("_cached_axes", None); res["pleasure"] = p
    elif args.task == "audit":
        res["audit"] = run_pain_audit(runner)
    else:
        res["pos_control"] = run_pos_control_optjk(runner)
    json.dump(res, open(out_path, "w"), indent=2)
    print(f"SAVED -> {out_path}", flush=True)
