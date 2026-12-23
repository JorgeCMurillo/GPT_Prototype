"""Canonical agent names, settings, controlled enums, and predicate checks for social interactions."""
from collections import Counter
import re

PLANNED_FAMILIES = (
    "helping_and_hindering",
    "requests_and_responses",
    "agreement_and_disagreement",
    "threats_and_incentives",
)

STATIVE_FAMILIES: frozenset[str] = frozenset()

INFERENCE_DIRECTIONS = frozenset({
    "forward",
    "reverse_diagnostic",
})

INFERENCE_STRENGTHS = frozenset({
    "entailed",
    "expected",
    "directional",
})

JUDGMENT_BASES = frozenset({
    "explicit_rule",
    "ordinary_expectation",
})

VALENCE_ALIGNMENTS = frozenset({
    "neutral",
    "aligned",
    "conflicting",
})

TIERS = frozenset({
    "simple_baseline",
    "binding_control",
    "dissociation",
    "reverse_diagnostic",
})

SETTINGS = frozenset({
    "household",
    "workplace",
    "school_study",
    "outdoor_nature",
    "street_transit",
    "shop_cafe",
    "sport_recreation",
})

QUERIED_PROPERTIES = frozenset({
    # Helping and hindering
    "goal_progress",
    "effect_direction",
    "effort_cost",
    "time_cost",
    "action_arrangement",
    "task_enablement",
    "prerequisite_action",
    # Requests and responses
    "request_commitment",
    "verbal_reply",
    "request_fulfillment",
    "observed_conduct",
    # Agreement and disagreement
    "position_alignment",
    "account_alignment",
    "expressed_stance",
    "claim_compatibility",
    "stance_engagement",
    # Threats and incentives
    "harm_source_intent",
    "harm_source_recovery",
    "harm_intent_recovery",
    "reward_vs_penalty",
    "prior_baseline_recovery",
    "consequence_recovery",
    "coercive_contingency",
    "induced_choice",
    "trigger_choice_recovery",
    "consequence_valence_recovery",
})

ANTECEDENT_TYPES = frozenset({
    "observed_effect",
    "observed_action",
    "observed_outcome",
    "observed_reply",
    "expressed_position",
    "announced_harm",
    "baseline_and_conditional",
    "conditional_vs_unconditional",
    "conditional_threat",
    "incentive_vs_threat",
    "interaction_label",
    "interaction_cue_conflict",
})

AGENT_NAMES = (
    "Maya",
    "Nora",
    "Kate",
    "Mia",
    "Zara",
    "Priya",
    "Hana",
    "Rosa",
    "Clara",
    "Amina",
    "Leo",
    "Owen",
    "Eli",
    "Jude",
    "Ben",
    "Ali",
    "Sam",
    "Omar",
    "Ravi",
    "Kenji",
)

NEGATION_WORDS = re.compile(
    r"\b(no|not|never|nobody|nothing|none|without|neither|nor|cannot|can't|doesn't|don't|didn't|won't|isn't|aren't|wasn't|weren't)\b",
    re.I,
)
FORBIDDEN_WORDS = re.compile(r"\b(identical|alike|north|south|east|west)\b", re.I)
GENDERED_PRONOUNS = re.compile(r"\b(he|she|him|her|his|hers|himself|herself)\b", re.I)

# Family-specific answer verdict labels checked for context/target leakage.
FAMILY_VERDICT_LABELS: dict[str, tuple[str, ...]] = {
    "helping_and_hindering": (
        "helps",
        "helped",
        "helping",
        "hinders",
        "hindered",
        "hindering",
        "obstructs",
        "obstructed",
        "enables",
        "enabled",
    ),
    "requests_and_responses": (
        "fulfills",
        "fulfilled",
        "fulfilling",
        "disobeys",
        "disobeyed",
    ),
    "agreement_and_disagreement": (
        "contradicts",
        "contradicted",
        "contradicting",
        "compatible",
        "incompatible",
    ),
    "threats_and_incentives": (
        "threaten",
        "threatens",
        "threatened",
        "threatening",
        "warn",
        "warns",
        "warned",
        "warning",
        "coerce",
        "coerces",
        "coerced",
        "coercive",
        "reward",
        "rewards",
        "penalty",
        "penalties",
        "bonus",
        "bonuses",
    ),
}

_AGENT_NAME_PATTERN = re.compile(
    r"\b(" + "|".join(re.escape(n) for n in sorted(AGENT_NAMES, key=len, reverse=True)) + r")\b"
)
_FAMILY_LABEL_PATTERNS = {
    fam: re.compile(
        r"\b(" + "|".join(re.escape(t) for t in sorted(labels, key=len, reverse=True)) + r")\b",
        re.I,
    )
    for fam, labels in FAMILY_VERDICT_LABELS.items()
}


def validate_catalog() -> None:
    """Validate that controlled vocabularies are non-empty and duplicate-free."""
    for name, items in (("PLANNED_FAMILIES", PLANNED_FAMILIES), ("AGENT_NAMES", AGENT_NAMES)):
        if not items:
            raise ValueError(f"{name}: catalog collection must be non-empty")
        lowered = [item.lower() for item in items]
        if len(set(lowered)) != len(lowered):
            raise ValueError(f"{name}: duplicate entries found")

    enums = {
        "INFERENCE_DIRECTIONS": INFERENCE_DIRECTIONS,
        "INFERENCE_STRENGTHS": INFERENCE_STRENGTHS,
        "JUDGMENT_BASES": JUDGMENT_BASES,
        "VALENCE_ALIGNMENTS": VALENCE_ALIGNMENTS,
        "TIERS": TIERS,
        "SETTINGS": SETTINGS,
        "QUERIED_PROPERTIES": QUERIED_PROPERTIES,
        "ANTECEDENT_TYPES": ANTECEDENT_TYPES,
    }
    for name, items in enums.items():
        if not items:
            raise ValueError(f"{name}: enum must be non-empty")

    if not STATIVE_FAMILIES.issubset(PLANNED_FAMILIES):
        raise ValueError("STATIVE_FAMILIES must be a subset of PLANNED_FAMILIES")


def detect_agents(text: str) -> list[str]:
    """Detect canonical agent names in order of first appearance."""
    seen: set[str] = set()
    ordered: list[str] = []
    for m in _AGENT_NAME_PATTERN.finditer(text):
        name = m.group(1)
        key = name.lower()
        if key not in seen:
            seen.add(key)
            ordered.append(name)
    return ordered


def check_predicate_leaks(row: dict) -> tuple[list[str], list[str]]:
    """Return (hard_errors, soft_warnings) for answer-revealing interaction verdict leaks."""
    hard_errors: list[str] = []
    soft_warnings: list[str] = []
    pid = row.get("pair_id", "<unknown>")
    family = row.get("family", "")
    pattern = _FAMILY_LABEL_PATTERNS.get(family)
    if pattern is None:
        return hard_errors, soft_warnings

    c_text = f"{row.get('Context1', '')} {row.get('Context2', '')}"
    t_text = f"{row.get('Target1', '')} {row.get('Target2', '')}"
    c_labels = {m.group(1).lower() for m in pattern.finditer(c_text)}
    t_labels = {m.group(1).lower() for m in pattern.finditer(t_text)}

    if row.get("inference_direction") == "forward":
        if family == "threats_and_incentives" and c_labels:
            hard_errors.append(
                f"{pid}: forward context leaks threat/incentive verdict label(s) {sorted(c_labels)}"
            )
        shared = sorted(c_labels & t_labels)
        if shared:
            soft_warnings.append(
                f"{pid}: forward target repeats context interaction label(s) {shared}"
            )
    elif row.get("inference_direction") == "reverse_diagnostic":
        shared = sorted(c_labels & t_labels)
        if shared:
            soft_warnings.append(
                f"{pid}: reverse target repeats context interaction label(s) {shared}"
            )

    return hard_errors, soft_warnings


def agent_inventory(rows: list[dict], *, core_only: bool = True) -> dict:
    """Summarize canonical names, settings, queried properties, and context openers across pairs."""
    selected = [r for r in rows if not (core_only and r.get("control"))]
    name_counts: Counter[str] = Counter()
    setting_counts: Counter[str] = Counter()
    property_counts: Counter[str] = Counter()
    strength_counts: Counter[str] = Counter()
    antecedent_counts: Counter[str] = Counter()
    valence_counts: Counter[str] = Counter()
    opener_counts: Counter[str] = Counter()

    for row in selected:
        first_toks = re.findall(r"[a-z]+", row["Context1"].lower())
        if first_toks:
            opener_counts[first_toks[0]] += 1

        for agent in detect_agents(f"{row['Context1']} {row['Context2']}"):
            name_counts[agent] += 1

        if row.get("setting"):
            setting_counts[row["setting"]] += 1
        if row.get("queried_property"):
            property_counts[row["queried_property"]] += 1
        if row.get("inference_strength"):
            strength_counts[row["inference_strength"]] += 1
        if row.get("antecedent_type"):
            antecedent_counts[row["antecedent_type"]] += 1
        if row.get("valence_alignment"):
            valence_counts[row["valence_alignment"]] += 1

    return {
        "pair_count": len(selected),
        "agent_names": dict(sorted(name_counts.items(), key=lambda kv: (-kv[1], kv[0]))),
        "settings": dict(sorted(setting_counts.items(), key=lambda kv: (-kv[1], kv[0]))),
        "queried_properties": dict(sorted(property_counts.items(), key=lambda kv: (-kv[1], kv[0]))),
        "inference_strengths": dict(sorted(strength_counts.items(), key=lambda kv: (-kv[1], kv[0]))),
        "antecedent_types": dict(sorted(antecedent_counts.items(), key=lambda kv: (-kv[1], kv[0]))),
        "valence_alignments": dict(sorted(valence_counts.items(), key=lambda kv: (-kv[1], kv[0]))),
        "context_openers": dict(sorted(opener_counts.items(), key=lambda kv: (-kv[1], kv[0]))),
    }
