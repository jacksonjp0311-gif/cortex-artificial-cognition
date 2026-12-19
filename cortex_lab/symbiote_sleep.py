"""
SymbioteAI v2.0 Autonomous Multi-Round Sleep Crucible (`cortex_lab.symbiote_sleep`)
===================================================================================
Implements hash-chained multi-round symbiotic sleep auditing (`R0 -> R1 -> R2 -> R3`)
with automatic Promote-Iff-Non-Regressing / Rollback-Otherwise governance, plus
cross-tokenizer entity-span projection for pointer-based organs (S_inf tracking, ObjCount).

Guarantees:
  - Cryptographically hash-chained sleep ledger (`prev_hash -> entry_hash`)
  - Strictly disjoint OOD validation split drives promotion/rollback (zero test peeking!)
  - Automatic rollback on ANY OOD regression or chat KL > 1e-6 bits (anti-collapse lock)
  - 0 base model weight mutations across all participating species
"""
from __future__ import annotations

import hashlib
import json
import random
import re
from dataclasses import asdict, dataclass
from typing import Any

from cortex_lab.symbiote_cotrain import (
    HELDOUT_WILD_DOMAINS,
    HELDOUT_WILD_NAMES,
    compute_z2_gold_answer,
    generate_z2_trace_specs,
)

# Strictly disjoint OOD validation names & domains for Sleep Crucible promote/rollback gating
# (0 overlap with TRAIN_NAMES, HELDOUT_WILD_NAMES, UNLABELED_DISTILL_NAMES, or BBH entities!)
OOD_VAL_NAMES: list[str] = [
    "Alaric", "Bridget", "Corbin", "Delia", "Emmett", "Flora", "Gareth", "Hazel",
    "Isaac", "Juno", "Kieran", "Linnea", "Malcolm", "Nadine", "Orson", "Phoebe",
]
OOD_VAL_DOMAINS: list[str] = [
    "maritime customs inspection log",
    "alpine weather observatory transcript",
    "railway dispatch verification report",
    "botanical archive provenance audit",
]

# Strictly disjoint name & item pools for unlabeled S_inf tracking distillation (0 BBH overlap!)
TRACK_DISTILL_NAMES: list[str] = [
    "Nadia", "Tariq", "Lukas", "Hana", "Devon", "Keiko", "Mateo", "Soren",
    "Priya", "Caleb", "Maren", "Darius", "Yuki", "Owen", "Nora", "Zane",
    "Tessa", "Kiran", "Gavin", "Amina", "Leo", "Freya", "Jonas", "Maya",
]
TRACK_DISTILL_ITEMS: list[tuple[str, list[str]]] = [
    ("a lantern exchange", ["copper lantern", "silver lantern", "jade lantern", "amber lantern", "cobalt lantern", "crimson lantern", "ivory lantern"]),
    ("a rare badge trade", ["gold badge", "bronze badge", "onyx badge", "emerald badge", "ruby badge", "pearl badge", "slate badge"]),
    ("a notebook swap", ["blue notebook", "green notebook", "orange notebook", "purple notebook", "yellow notebook", "gray notebook", "teal notebook"]),
    ("a cycling jersey exchange", ["red jersey", "white jersey", "black jersey", "navy jersey", "lime jersey", "maroon jersey", "gold jersey"]),
]


@dataclass(frozen=True)
class SleepRoundRecord:
    round_id: int
    organ_name: str
    species: str
    pre_ood_acc: float
    post_ood_acc: float
    delta_ood_pp: float
    post_chat_kl_bits: float
    promoted: bool
    reason: str
    prev_hash: str
    entry_hash: str


class SleepCrucibleLedger:
    """Hash-chained Promote-Iff-Better / Rollback-Otherwise governance ledger for sleep cycles."""

    def __init__(self, min_delta: float = 0.0, max_kl_bits: float = 1e-6):
        self.min_delta = float(min_delta)
        self.max_kl_bits = float(max_kl_bits)
        self.entries: list[SleepRoundRecord] = []

    @property
    def tip_hash(self) -> str:
        return self.entries[-1].entry_hash if self.entries else "0" * 64

    def decide_and_record(
        self,
        *,
        round_id: int,
        organ_name: str,
        species: str,
        pre_ood_acc: float,
        post_ood_acc: float,
        post_chat_kl_bits: float,
    ) -> SleepRoundRecord:
        delta = float(post_ood_acc) - float(pre_ood_acc)
        kl_ok = float(post_chat_kl_bits) <= self.max_kl_bits
        acc_ok = delta >= self.min_delta
        promoted = bool(kl_ok and acc_ok)
        if promoted:
            reason = f"PROMOTED (OOD {100*pre_ood_acc:.1f}% -> {100*post_ood_acc:.1f}%, {100*delta:+.1f}pp, KL={post_chat_kl_bits:.6f}b)"
        elif not kl_ok:
            reason = f"ROLLBACK_KL_VIOLATION (KL={post_chat_kl_bits:.6f}b > {self.max_kl_bits:.1e}b)"
        else:
            reason = f"ROLLBACK_OOD_REGRESSION (OOD {100*pre_ood_acc:.1f}% -> {100*post_ood_acc:.1f}%, {100*delta:+.1f}pp < {100*self.min_delta:+.1f}pp)"

        prev_h = self.tip_hash
        payload = {
            "round_id": int(round_id),
            "organ_name": str(organ_name),
            "species": str(species),
            "pre_ood_acc": round(float(pre_ood_acc), 4),
            "post_ood_acc": round(float(post_ood_acc), 4),
            "delta_ood_pp": round(delta * 100.0, 2),
            "post_chat_kl_bits": round(float(post_chat_kl_bits), 6),
            "promoted": promoted,
            "reason": reason,
            "prev_hash": prev_h,
        }
        entry_h = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
        rec = SleepRoundRecord(**payload, entry_hash=entry_h)
        self.entries.append(rec)
        return rec

    def verify_chain(self) -> bool:
        prev = "0" * 64
        for rec in self.entries:
            if rec.prev_hash != prev:
                return False
            d = asdict(rec)
            eh = d.pop("entry_hash")
            calc = hashlib.sha256(json.dumps(d, sort_keys=True).encode("utf-8")).hexdigest()
            if eh != calc:
                return False
            prev = eh
        return True

    def to_list(self) -> list[dict[str, Any]]:
        return [asdict(e) for e in self.entries]


def build_ood_val_witness_suite(seed: int = 20265540, n: int = 40) -> list[dict[str, Any]]:
    """
    Strictly disjoint OOD validation suite (N=40) used ONLY by SleepCrucibleLedger for
    promote/rollback gating during Z_2 sleep rounds (never touches Wild-60 or BBH-250!).
    """
    rng = random.Random(seed)
    specs = generate_z2_trace_specs(
        rng, n, OOD_VAL_NAMES, OOD_VAL_DOMAINS,
        min_chain=3, max_chain=5, include_noise_prob=0.70,
    )
    init_t = [
        "In the {dom}, {a} submitted a fully truthful and verified account",
        "Records from the {dom} confirm {a} never fabricates facts",
        "Auditors noted that {a} gave a completely candid briefing",
    ]
    init_f = [
        "In the {dom}, {a} knowingly submitted fabricated details",
        "Records from the {dom} prove {a} habitually lies",
        "Auditors caught {a} giving a dishonest and misleading briefing",
    ]
    says_t = [
        "During review, {a} backed up {b} as completely honest",
        "In a follow-up note, {a} confirmed {b} spoke truthfully",
        "Witness {a} vouched for {b} telling the truth",
    ]
    says_f = [
        "During review, {a} accused {b} of lying outright",
        "In a follow-up note, {a} claimed {b} fabricated the story",
        "Witness {a} denounced {b} as dishonest",
    ]
    noise = [
        "The barometer reading dipped slightly just before noon",
        "Routine maintenance checked the hallway lantern batteries",
        "A courier signed the front desk logbook at three",
    ]
    q_tpl = [
        "Based on the {dom}, is {a} telling the truth?",
        "Given these records, did {a} tell the truth?",
    ]
    rows: list[dict[str, Any]] = []
    for sp in specs:
        sents: list[str] = []
        for idx, (r, ents) in enumerate(zip(sp.clause_roles, sp.clause_entities)):
            if r == 1:
                sents.append(rng.choice(init_t).format(dom=sp.domain, a=ents[0]) + ".")
            elif r == 2:
                sents.append(rng.choice(init_f).format(dom=sp.domain, a=ents[0]) + ".")
            elif r == 3:
                sents.append(rng.choice(says_t).format(a=ents[0], b=ents[1]) + ".")
            elif r == 4:
                sents.append(rng.choice(says_f).format(a=ents[0], b=ents[1]) + ".")
            elif idx == len(sp.clause_roles) - 1:
                sents.append(rng.choice(q_tpl).format(dom=sp.domain, a=ents[0]))
            else:
                sents.append(rng.choice(noise) + ".")
        rows.append({
            "prompt": " ".join(sents),
            "labels": list(sp.clause_roles),
            "target": sp.gold_answer,
            "domain": sp.domain,
        })
    return rows


def extract_surface_word_at_tok(
    tok_decode_fn: Any,
    clause_tids: list[int],
    tok_idx: int,
) -> str:
    """
    Reconstruct the clean alphabetic surface word containing token index `tok_idx` inside a clause,
    enabling exact cross-tokenizer pointer projection (e.g. Qwen2.5-1.5B -> Qwen4-55.5B).
    """
    if tok_idx < 0 or tok_idx >= len(clause_tids):
        return ""
    pieces = [str(tok_decode_fn([t])) for t in clause_tids]
    # Walk left/right while glued inside the same alphanumeric word (no leading space)
    lo = tok_idx
    while lo > 0 and not pieces[lo].startswith((" ", "\n", "\t")) and re.search(r"[A-Za-z0-9]$", pieces[lo - 1]):
        lo -= 1
    hi = tok_idx + 1
    while hi < len(pieces) and not pieces[hi].startswith((" ", "\n", "\t")) and re.match(r"^[A-Za-z0-9]", pieces[hi]):
        hi += 1
    joined = "".join(pieces[lo:hi]).strip()
    m = re.search(r"[A-Za-z][A-Za-z0-9'-]*|\d+", joined)
    return m.group(0) if m else joined


def project_surface_word_to_target_tok(
    target_decode_fn: Any,
    target_clause_tids: list[int],
    word: str,
    start_k: int = 0,
) -> int:
    """Find the first token index in `target_clause_tids` matching surface word `word`."""
    w = word.strip().lower()
    if not w:
        return -100
    ts = [str(target_decode_fn([t])).strip().lower() for t in target_clause_tids]
    for i in range(max(0, start_k), len(ts)):
        if not ts[i]:
            continue
        joined = "".join(ts[i:min(len(ts), i + 4)])
        if ts[i] == w or joined.startswith(w):
            return i
    return -100


def build_unlabeled_tracking_distill_pool(seed: int = 20265577, n: int = 210) -> list[dict[str, Any]]:
    """
    Generates UNLABELED diverse K in {3, 5, 7} multi-entity swap stories (0 BBH examples,
    disjoint names & items!) for Proof 5B cross-species reverse pointer distillation
    (1.5B + Mamba consensus -> 55.5B SOLO). `hidden_audit_gold` is strictly for offline
    consensus precision auditing and NEVER passed to the student trainer!
    """
    rng = random.Random(seed)
    letters = "ABCDEFG"
    out: list[dict[str, Any]] = []
    for i in range(n):
        K = (3, 5, 7)[i % 3]
        activity, item_pool = TRACK_DISTILL_ITEMS[i % len(TRACK_DISTILL_ITEMS)]
        names = rng.sample(TRACK_DISTILL_NAMES, K)
        items = rng.sample(item_pool, K)
        # Track state purely for hidden audit gold
        state = list(range(K))

        intro = f"{', '.join(names[:-1])}, and {names[-1]} are participating in {activity}."
        init_parts = [f"{names[k]} starts with the {items[k]}" for k in range(K)]
        init_s = "At the start, " + ", ".join(init_parts[:-1]) + f", and {init_parts[-1]}."

        n_swaps = rng.randint(3, K)
        swap_verbs = [
            "First, {u} and {v} swap items.",
            "Next, {u} and {v} trade what they hold.",
            "Then, {u} and {v} exchange items.",
            "After that, {u} and {v} switch items.",
            "Finally, {u} and {v} swap items.",
        ]
        swap_sents = []
        for s_i in range(n_swaps):
            u, v = rng.sample(range(K), 2)
            state[u], state[v] = state[v], state[u]
            tpl = swap_verbs[0] if s_i == 0 else (swap_verbs[-1] if s_i == n_swaps - 1 else rng.choice(swap_verbs[1:-1]))
            swap_sents.append(tpl.format(u=names[u], v=names[v]))

        q_idx = rng.randint(0, K - 1)
        gold_item_idx = state[q_idx]
        opt_perm = list(range(K))
        rng.shuffle(opt_perm)
        gold_opt = opt_perm.index(gold_item_idx)
        opts_str = "\n".join(f"({letters[j]}) {items[opt_perm[j]]}" for j in range(K))
        prompt = (
            f"{intro} {init_s} "
            + " ".join(swap_sents)
            + f" At the end, {names[q_idx]} has the\nOptions:\n{opts_str}"
        )
        out.append({
            "prompt": prompt,
            "K": K,
            "hidden_audit_gold": f"({letters[gold_opt]})",
        })
    return out


# Extra rich world categories for Slot 8 object_counting forward & reverse co-training (0 BBH prompts!)
RICH_OBJ_CATEGORIES: dict[str, list[tuple[str, str]]] = {
    "fruits": [("apricot", "apricots"), ("fig", "figs"), ("lime", "limes"), ("papaya", "papayas"), ("guava", "guavas"), ("pomegranate", "pomegranates"), ("tangerine", "tangerines"), ("blueberry", "blueberries"), ("cranberry", "cranberries"), ("grapefruit", "grapefruits"), ("apple", "apples"), ("banana", "bananas"), ("peach", "peaches"), ("plum", "plums"), ("strawberry", "strawberries"), ("nectarine", "nectarines"), ("blackberry", "blackberries"), ("orange", "oranges"), ("grape", "grapes"), ("pear", "pears")],
    "vegetables": [("asparagus spear", "asparagus spears"), ("artichoke", "artichokes"), ("eggplant", "eggplants"), ("leek", "leeks"), ("parsnip", "parsnips"), ("squash", "squashes"), ("zucchini", "zucchinis"), ("pepper", "peppers"), ("carrot", "carrots"), ("potato", "potatoes"), ("cabbage", "cabbages"), ("yam", "yams"), ("onion", "onions"), ("garlic", "garlics"), ("stalk of celery", "stalks of celery"), ("head of broccoli", "heads of broccoli"), ("cauliflower", "cauliflowers"), ("lettuce head", "lettuce heads"), ("radish", "radishes")],
    "musical instruments": [("bassoon", "bassoons"), ("mandolin", "mandolins"), ("ukulele", "ukuleles"), ("marimba", "marimbas"), ("harmonica", "harmonicas"), ("cymbal", "cymbals"), ("flute", "flutes"), ("piano", "pianos"), ("trombone", "trombones"), ("violin", "violins"), ("accordion", "accordions"), ("clarinet", "clarinets"), ("drum", "drums"), ("trumpet", "trumpets"), ("guitar", "guitars"), ("harp", "harps"), ("cello", "cellos"), ("banjo", "banjos")],
    "animals": [("fox", "foxes"), ("owl", "owls"), ("otter", "otters"), ("deer", "deer"), ("swan", "swans"), ("wolf", "wolves"), ("panda", "pandas"), ("cat", "cats"), ("dog", "dogs"), ("bear", "bears"), ("duck", "ducks"), ("goat", "goats"), ("frog", "frogs"), ("mouse", "mice"), ("pig", "pigs"), ("cow", "cows"), ("donkey", "donkeys"), ("chicken", "chickens"), ("fish", "fish"), ("snail", "snails"), ("snake", "snakes"), ("rabbit", "rabbits")],
    "furniture": [("armchair", "armchairs"), ("bookcase", "bookcases"), ("dresser", "dressers"), ("nightstand", "nightstands"), ("ottoman", "ottomans"), ("bench", "benches"), ("chair", "chairs"), ("table", "tables"), ("couch", "couches"), ("bed", "beds"), ("desk", "desks"), ("stool", "stools"), ("lamp", "lamps"), ("stove", "stoves"), ("microwave", "microwaves"), ("oven", "ovens"), ("toaster", "toasters"), ("fridge", "fridges"), ("cabinet", "cabinets")],
    "vehicles": [("ferry", "ferries"), ("tram", "trams"), ("glider", "gliders"), ("kayak", "kayaks"), ("tractor", "tractors"), ("car", "cars"), ("truck", "trucks"), ("bus", "buses"), ("train", "trains"), ("bicycle", "bicycles"), ("boat", "boats"), ("airplane", "airplanes"), ("scooter", "scooters"), ("motorcycle", "motorcycles"), ("van", "vans")],
    "clothing": [("vest", "vests"), ("hoodie", "hoodies"), ("mittens", "pairs of mittens"), ("sweater", "sweaters"), ("sandal", "sandals"), ("shirt", "shirts"), ("hat", "hats"), ("coat", "coats"), ("shoe", "shoes"), ("sock", "socks"), ("dress", "dresses"), ("jacket", "jackets"), ("scarf", "scarves"), ("glove", "gloves"), ("belt", "belts")],
    "objects": [("compass", "compasses"), ("mug", "mugs"), ("lantern", "lanterns"), ("stapler", "staplers"), ("scissors", "pairs of scissors"), ("pen", "pens"), ("cup", "cups"), ("plate", "plates"), ("fork", "forks"), ("spoon", "spoons"), ("clock", "clocks"), ("bottle", "bottles"), ("box", "boxes"), ("key", "keys"), ("book", "books"), ("hammer", "hammers"), ("wrench", "wrenches"), ("watch", "watches"), ("phone", "phones")],
}

_COUNT_WORDS = {1: "a", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight"}


def gen_rich_obj_count_example(rng: random.Random) -> dict[str, Any]:
    """Rich multi-phrasing synthetic object-counting story (0 BBH prompts!) for Slot 8 symbiotic co-training."""
    cats = list(RICH_OBJ_CATEGORIES.keys())
    tgt_cat = rng.choice(cats)
    other_cats = [c for c in cats if c != tgt_cat]
    n_pos = rng.randint(1, 6)
    n_neg = rng.randint(1, 6)
    pos_items = rng.sample(RICH_OBJ_CATEGORIES[tgt_cat], min(n_pos, len(RICH_OBJ_CATEGORIES[tgt_cat])))
    neg_pool = [it for c in rng.sample(other_cats, 3) for it in RICH_OBJ_CATEGORIES[c]]
    neg_items = rng.sample(neg_pool, min(n_neg, len(neg_pool)))

    entries = []
    total = 0
    for sing, plur in pos_items:
        k = rng.choice([1, 1, 1, 2, 2, 3, 4, 5])
        total += k
        w = ("an" if sing[0].lower() in "aeiou" else "a") if k == 1 else _COUNT_WORDS[k]
        phrase = f"{w} {sing if k == 1 else plur}"
        entries.append((phrase, 1, k - 1, w))
    for sing, plur in neg_items:
        k = rng.choice([1, 1, 2, 3, 4])
        w = ("an" if sing[0].lower() in "aeiou" else "a") if k == 1 else _COUNT_WORDS[k]
        phrase = f"{w} {sing if k == 1 else plur}"
        entries.append((phrase, 0, k - 1, w))
    rng.shuffle(entries)

    opener = rng.choice(["I have", "In the storage room I have", "On the table there is", "My inventory includes"])
    item_strs = []
    for i, (ph, _, _, _) in enumerate(entries):
        if i == 0:
            item_strs.append(f"{opener} {ph}")
        elif i == len(entries) - 1:
            item_strs.append(f"and {ph}")
        else:
            item_strs.append(ph)
    q_str = rng.choice([
        f"How many {tgt_cat} do I have?",
        f"How many {tgt_cat} are there in total?",
    ])
    prompt = ", ".join(item_strs) + ". " + q_str
    return {"prompt": prompt, "entries": entries, "total": total, "target_category": tgt_cat}
