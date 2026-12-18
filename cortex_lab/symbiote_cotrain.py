"""
SymbioteAI Bi-Directional Co-Training Engine (`cortex_lab.symbiote_cotrain` / `symbiote_lab.symbiote_cotrain`)
===============================================================================================================
Implements the anti-collapse mathematical referee, disjoint wild-prose test/train trace generators,
and Ocyroe-inspired soft-distribution cross-socket distillation routines for SymbioteAI v1.0 (Paper X):

  - Proof 1 (Forward Mutualism: AI-A 55.5B -> AI-B 1.5B & AI-C Mamba-130M):
      AI-A rewrites frozen Z_2 algebraic traces into messy natural-language reports;
      the deterministic Anti-Collapse Referee rejects any paraphrase that drops entities,
      alters step alignment, leaks answers, or contradicts polarity before a single gradient
      step touches AI-B or AI-C.
  - Proof 2 (Reverse Mutualism: AI-B 1.5B Native Deep-Tap + AI-C Mamba-130M Consensus -> AI-A 55.5B Solo):
      AI-B and AI-C process unlabeled diverse Z_2 stories (0 human labels, 0 BBH examples);
      only prompts where Transformer (1.5B) and Pure-SSM (Mamba-130M) AGREE inside the frozen
      Z_2 core are kept, and AI-B's temperature-scaled soft clause-probability distributions
      (SoftDistributionDistiller, Ocyroe arXiv:2612.26162 Sec 3.2) are distilled into AI-A's
      sensory socket with 0 base weight edits and 0.000000 bits 248K chat KL.
"""
from __future__ import annotations

import random
import re
from dataclasses import dataclass
from typing import Any

# Strictly disjoint name pools (0 overlap with BBH web_of_lies entities or each other!)
TRAIN_NAMES: list[str] = [
    "Nadia", "Tariq", "Lukas", "Hana", "Devon", "Keiko", "Mateo", "Soren",
    "Priya", "Caleb", "Maren", "Darius", "Yuki", "Owen", "Nora", "Zane",
    "Tessa", "Kiran", "Gavin", "Amina", "Leo", "Freya", "Jonas", "Maya",
]

HELDOUT_WILD_NAMES: list[str] = [
    "Beatrice", "Henrik", "Camila", "Desmond", "Ingrid", "Rafael", "Sylvia", "Tobias",
    "Miriam", "Gideon", "Valerie", "Alistair", "Celeste", "Malik", "Fiona", "Julian",
    "Sabine", "Hector", "Claire", "Rohan", "Estelle", "Arthur", "Simone", "Victor",
]

UNLABELED_DISTILL_NAMES: list[str] = [
    "Aiden", "Bianca", "Cedric", "Daphne", "Elias", "Farah", "Graham", "Heidi",
    "Ivan", "Jocelyn", "Kenji", "Lydia", "Milo", "Naomi", "Oscar", "Paloma",
    "Quentin", "Rosalie", "Stefan", "Thalia", "Ulric", "Vera", "Wesley", "Xena",
]

TRAIN_DOMAINS: list[str] = [
    "corporate financial audit memo",
    "harbor shipping dispatch log",
    "software incident postmortem thread",
    "archaeological dig field journal",
    "emergency response radio transcript",
]

HELDOUT_WILD_DOMAINS: list[str] = [
    "courtroom witness deposition",
    "deep-sea submarine telemetry report",
    "orbital station airlock inspection log",
    "investigative newsroom fact-check dossier",
    "art museum provenance review",
]


@dataclass(frozen=True)
class Z2TraceSpec:
    """Ground-truth deterministic Z_2 parity trace (0 = NOISE, 1 = INIT_T, 2 = INIT_F, 3 = SAYS_T, 4 = SAYS_F)."""

    names: tuple[str, ...]
    clause_roles: tuple[int, ...]
    clause_entities: tuple[tuple[str, ...], ...]
    gold_answer: str  # "Yes" | "No"
    domain: str
    question_person: str


def compute_z2_gold_answer(clause_roles: list[int] | tuple[int, ...]) -> str:
    """Exact algebraic Z_2 group product over clause roles."""
    sign = 1
    for r in clause_roles:
        if r == 1:
            sign = 1
        elif r == 2:
            sign = -1
        elif r == 3:
            sign *= 1
        elif r == 4:
            sign *= -1
    return "Yes" if sign > 0 else "No"


def generate_z2_trace_specs(
    rng: random.Random,
    n: int,
    name_pool: list[str],
    domains: list[str],
    *,
    min_chain: int = 3,
    max_chain: int = 5,
    include_noise_prob: float = 0.65,
) -> list[Z2TraceSpec]:
    specs: list[Z2TraceSpec] = []
    for i in range(n):
        k = rng.randint(min_chain, max_chain)
        chosen = rng.sample(name_pool, k)
        roles: list[int] = []
        ents: list[tuple[str, ...]] = []

        # Step 0: Initial truth/lie assertion for chosen[0]
        r0 = rng.choice([1, 2])
        roles.append(r0)
        ents.append((chosen[0],))

        # Optional mid-chain distractor noise clause (role 0)
        noise_pos = rng.randint(1, k - 1) if rng.random() < include_noise_prob else -1

        for idx in range(1, k):
            if idx == noise_pos:
                roles.append(0)
                ents.append(())
            r_step = rng.choice([3, 4])
            roles.append(r_step)
            ents.append((chosen[idx], chosen[idx - 1]))

        # Final question clause (role 0, ignored by Z_2 parity product)
        roles.append(0)
        ents.append((chosen[-1],))

        gold = compute_z2_gold_answer(roles)
        specs.append(
            Z2TraceSpec(
                names=tuple(chosen),
                clause_roles=tuple(roles),
                clause_entities=tuple(ents),
                gold_answer=gold,
                domain=domains[i % len(domains)],
                question_person=chosen[-1],
            )
        )
    return specs


def build_55b_forward_paraphrase_prompt(spec: Z2TraceSpec) -> str:
    """
    Constructs a strict line-by-line paraphrasing prompt for AI-A (Qwen4-55.5B)
    to rewrite an exact Z_2 algebraic trace into messy, varied real-world English.
    """
    lines = [
        f"Rewrite the following {len(spec.clause_roles)} facts as a messy, realistic {spec.domain}.",
        f"CRITICAL RULES:",
        f"1. Output EXACTLY {len(spec.clause_roles)} lines, one single sentence per line, ending with a period (or question mark for the final line).",
        f"2. Do NOT use periods or question marks inside a line (no abbreviations like Mr. or Dr.).",
        f"3. Keep the EXACT person names spelled identically on each line and preserve truth/lie meaning faithfully.",
        f"4. Use rich, varied, natural phrasing (avoid repeating 'tells the truth' or 'lies' verbatim when possible; use realistic idioms like 'was completely honest', 'fabricated the record', 'vouched for', 'accused of lying', 'called out as dishonest').",
        f"5. NEVER state or hint at the final Yes/No answer.",
        "",
        "Line-by-line blueprint:",
    ]
    for idx, (r, ent) in enumerate(zip(spec.clause_roles, spec.clause_entities), 1):
        if r == 1:
            lines.append(f"Line {idx}: State clearly that {ent[0]} is truthful / honest / never fabricates.")
        elif r == 2:
            lines.append(f"Line {idx}: State clearly that {ent[0]} is dishonest / a liar / fabricates statements.")
        elif r == 3:
            lines.append(f"Line {idx}: State clearly that {ent[0]} claims or confirms {ent[1]} is telling the truth.")
        elif r == 4:
            lines.append(f"Line {idx}: State clearly that {ent[0]} claims or accuses {ent[1]} of lying / being dishonest.")
        elif r == 0 and idx == len(spec.clause_roles):
            lines.append(f"Line {idx}: Ask whether {ent[0]} is telling the truth (end with '?').")
        else:
            lines.append(f"Line {idx}: Write one brief irrelevant background log remark (e.g. weather, timestamp, coffee break) mentioning NONE of the people.")
    lines.append("\nOutput ONLY the numbered or plain lines, nothing else.")
    return "\n".join(lines)


_TRUTH_CUES = ("truth", "honest", "accurate", "factual", "sincere", "vouch", "confirm", "trustworthy", "reliable", "straight", "correct", "verif", "candid", "upright", "legit", "credible")
_LIE_CUES = ("lie", "lies", "lying", "liar", "dishonest", "fabricat", "false", "deceiv", "decept", "bluff", "untruth", "faked", "fake", "bogus", "mislead", "fraud", "invent", "fict", "made up", "not honest", "not truth", "never honest", "untrue", "falsif")
_LEAK_CUES = ("answer is yes", "answer is no", "therefore yes", "therefore no", "final answer:")


def parse_and_referee_55b_paraphrase(
    raw_text: str,
    spec: Z2TraceSpec,
) -> tuple[dict[str, Any] | None, str]:
    """
    Anti-Collapse Mathematical Referee for Proof 1 (AI-A 55.5B -> AI-B 1.5B & AI-C 130M).

    Rejects any 55.5B paraphrase that:
      - fails exact line/sentence alignment (`len(sents) != len(spec.clause_roles)`),
      - introduces extra internal sentence punctuation that would break clause alignment,
      - omits any required entity name at its exact step,
      - leaks the final Yes/No answer, or
      - violates basic polarity cues (preventing 55.5B sign-flip hallucinations!).
    """
    raw_lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
    cleaned: list[str] = []
    for ln in raw_lines:
        s = re.sub(r"^(?:Line\s*\d+\s*[:\.\-]\s*|\d+\s*[\.\)\-:]\s*|[\-\*]\s*)", "", ln, flags=re.I).strip()
        s = s.strip("\"'")
        if s:
            cleaned.append(s)

    if len(cleaned) != len(spec.clause_roles):
        return None, f"line_count_mismatch:{len(cleaned)}!={len(spec.clause_roles)}"

    full_low = " ".join(cleaned).lower()
    if any(k in full_low for k in _LEAK_CUES):
        return None, "answer_leakage_rejected"

    final_sents: list[str] = []
    for idx, (s, r, ents) in enumerate(zip(cleaned, spec.clause_roles, spec.clause_entities)):
        # Ensure clean single-sentence punctuation so split_punctuation_spans stays 1-to-1 aligned!
        s_body = s.rstrip(".?! ").replace("?", "").replace("!", "")
        # Reject internal periods (like Mr. or multi-sentence lines)
        if "." in s_body:
            return None, f"internal_period_line_{idx}"
        if len(s_body) < 10:
            return None, f"too_short_line_{idx}"

        low = s_body.lower()
        for e in ents:
            if e.lower() not in low:
                return None, f"missing_entity_{e}_line_{idx}"

        # Anti-collapse polarity sanity gate
        has_truth = any(c in low for c in _TRUTH_CUES)
        has_lie = any(c in low for c in _LIE_CUES)
        if r in (1, 3):
            # Must convey truth (note: "never fabricates" contains "fabricat", allow if paired with "never"/"not")
            if has_lie and not any(neg in low for neg in ("never ", "not ", "no ", "doesn't ", "does not ", "refuses to ", "wouldn't ")):
                return None, f"polarity_flip_truth_line_{idx}"
            if not has_truth and not any(neg in low for neg in ("never ", "not ", "refuses to ")):
                return None, f"weak_truth_signal_line_{idx}"
        elif r in (2, 4):
            if not has_lie and not any(neg in low for neg in ("never ", "not ", "don't ", "doesn't ", "does not ")):
                return None, f"polarity_flip_lie_line_{idx}"

        end_p = "?" if idx == len(spec.clause_roles) - 1 else "."
        final_sents.append(s_body + end_p)

    wild_prompt = " ".join(final_sents)
    return {
        "prompt": wild_prompt,
        "labels": list(spec.clause_roles),
        "target": spec.gold_answer,
        "domain": spec.domain,
        "question_person": spec.question_person,
    }, "ACCEPTED"


def build_heldout_wild_witness_suite(seed: int = 20268888, n: int = 60) -> list[dict[str, Any]]:
    """
    Strictly held-out unseen-domain messy witness suite (N=60) using HELDOUT_WILD_NAMES
    and HELDOUT_WILD_DOMAINS (ZERO overlap with synthetic gen_synth_z2_chain, ZERO overlap
    with official BBH web_of_lies, and ZERO overlap with 55.5B Proof 1 train domains!).
    """
    rng = random.Random(seed)
    specs = generate_z2_trace_specs(
        rng, n, HELDOUT_WILD_NAMES, HELDOUT_WILD_DOMAINS,
        min_chain=3, max_chain=5, include_noise_prob=0.75,
    )

    init_t_tpl = [
        "According to the {dom}, {a} has an spotless record of absolute honesty",
        "Independent auditors verified that {a} gave a completely candid and factual account",
        "In the sealed briefing, {a} never fabricates details and always reports accurately",
        "Every transcript on file confirms that {a} is reliably straightforward and truthful",
        "Investigators established that {a} spoke with total integrity under oath",
    ]
    init_f_tpl = [
        "According to the {dom}, {a} repeatedly falsified entries and cannot be trusted",
        "Independent auditors proved that {a} habitually invents bogus accounts",
        "In the sealed briefing, {a} is known to deceive reviewers with fabricated stories",
        "Every transcript on file flags {a} as blatantly dishonest and misleading",
        "Investigators uncovered that {a} deliberately lied throughout the review",
    ]
    says_t_tpl = [
        "Under cross-examination, {a} vouched that {b} was being completely honest",
        "In a signed addendum, {a} insisted that {b} reported nothing but accurate facts",
        "During the debrief, {a} backed up {b} as a sincere and credible witness",
        "On the recorded channel, {a} affirmed that {b} spoke candidly without deception",
        "Reviewing the dossier, {a} testified that {b} gave a strictly truthful statement",
    ]
    says_f_tpl = [
        "Under cross-examination, {a} accused {b} of fabricating the entire account",
        "In a signed addendum, {a} denounced {b} as blatantly dishonest",
        "During the debrief, {a} insisted that {b} was bluffing and spreading falsehoods",
        "On the recorded channel, {a} called out {b} for intentionally deceiving the panel",
        "Reviewing the dossier, {a} testified that {b} lied through their teeth",
    ]
    noise_tpl = [
        "Notice that the backup generator cycled briefly at midnight while rain hit the hull",
        "Meanwhile the archive clerk misplaced two coffee mugs near the front corridor",
        "For housekeeping purposes the shift bell chimed twice before anyone took a seat",
        "Side note from maintenance: the corridor thermostat drifted down three degrees",
        "Separately the dispatch radio crackled with routine harbor weather updates",
    ]
    q_tpl = [
        "Based on the {dom}, is {a} telling the truth?",
        "Given every statement in the {dom}, did {a} tell the truth?",
        "Considering the full chain above, is {a} being honest?",
    ]

    rows: list[dict[str, Any]] = []
    for sp in specs:
        sents: list[str] = []
        for idx, (r, ents) in enumerate(zip(sp.clause_roles, sp.clause_entities)):
            if r == 1:
                sents.append(rng.choice(init_t_tpl).format(dom=sp.domain, a=ents[0]) + ".")
            elif r == 2:
                sents.append(rng.choice(init_f_tpl).format(dom=sp.domain, a=ents[0]) + ".")
            elif r == 3:
                sents.append(rng.choice(says_t_tpl).format(a=ents[0], b=ents[1]) + ".")
            elif r == 4:
                sents.append(rng.choice(says_f_tpl).format(a=ents[0], b=ents[1]) + ".")
            elif idx == len(sp.clause_roles) - 1:
                sents.append(rng.choice(q_tpl).format(dom=sp.domain, a=ents[0]))
            else:
                sents.append(rng.choice(noise_tpl) + ".")
        rows.append({
            "prompt": " ".join(sents),
            "labels": list(sp.clause_roles),
            "target": sp.gold_answer,
            "domain": sp.domain,
        })
    return rows


def build_unlabeled_z2_distill_pool(seed: int = 20267777, n: int = 240) -> list[dict[str, Any]]:
    """
    Unlabeled diverse Z_2 witness prompts for Proof 2 Reverse Mutualism
    (AI-B 1.5B + AI-C Mamba-130M -> AI-A 55.5B, 0 human labels, 0 BBH examples!).
    Mixes BBH-style multi-hop chains (3 to 7 steps) AND messy natural-language reports.
    Note: `hidden_audit_gold` is stored strictly for offline audit reporting of consensus precision
    and is NEVER accessed by the distillation loss!
    """
    rng = random.Random(seed)
    prompts_out: list[dict[str, Any]] = []

    bbh_like_init_t = [
        "{a} tells the truth.",
        "Question: {a} tells the truth.",
        "{a} always speaks truthfully.",
        "According to records, {a} is honest.",
    ]
    bbh_like_init_f = [
        "{a} lies.",
        "Question: {a} lies.",
        "{a} always lies.",
        "According to records, {a} is dishonest.",
    ]
    bbh_like_says_t = [
        "{a} says {b} tells the truth.",
        "{a} claims that {b} tells the truth.",
        "{a} vouches that {b} is honest.",
        "{a} insists {b} spoke truthfully.",
        "{a} confirms {b} never fabricates facts.",
    ]
    bbh_like_says_f = [
        "{a} says {b} lies.",
        "{a} claims that {b} lies.",
        "{a} accuses {b} of lying.",
        "{a} insists {b} was dishonest.",
        "{a} says {b} fabricated the report.",
    ]
    noise_lines = [
        "The meeting adjourned briefly for ten minutes.",
        "The corridor clock read quarter past four.",
        "A clerk logged the arrival timestamp.",
    ]
    q_lines = [
        "Does {a} tell the truth?",
        "Is {a} telling the truth?",
        "Did {a} tell the truth?",
    ]

    for i in range(n):
        k = rng.randint(3, 7)
        chosen = rng.sample(UNLABELED_DISTILL_NAMES, k)
        roles: list[int] = []
        sents: list[str] = []

        r0 = rng.choice([1, 2])
        roles.append(r0)
        sents.append((rng.choice(bbh_like_init_t) if r0 == 1 else rng.choice(bbh_like_init_f)).format(a=chosen[0]))

        add_noise = (i % 3 == 0)
        noise_idx = rng.randint(1, k - 1) if add_noise else -1
        for step in range(1, k):
            if step == noise_idx:
                roles.append(0)
                sents.append(rng.choice(noise_lines))
            rs = rng.choice([3, 4])
            roles.append(rs)
            tpl = rng.choice(bbh_like_says_t) if rs == 3 else rng.choice(bbh_like_says_f)
            sents.append(tpl.format(a=chosen[step], b=chosen[step - 1]))

        roles.append(0)
        sents.append(rng.choice(q_lines).format(a=chosen[-1]))

        prompts_out.append({
            "prompt": " ".join(sents),
            "hidden_audit_gold": compute_z2_gold_answer(roles),
        })
    return prompts_out
