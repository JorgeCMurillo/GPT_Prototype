"""Canonical agent names, roles, settings, and predicate checks for social relations."""
from collections import Counter
import re

PLANNED_FAMILIES = (
    "familiarity",
    "affiliation",
    "goal_interdependence",
    "authority",
    "instruction_and_guidance",
    "caregiving",
    "exchange_and_obligation",
)

# Passive-voice controls are allowed selectively on natural transitive action clauses.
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
    "role_definition",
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
    "familiarity",
    "affiliation",
    "goal_interdependence",
    "authority",
    "instruction",
    "caregiving",
    "exchange_obligation",
    "epistemic_access",
    "relational_behavior",
    "match_outcome",
})

ANTECEDENT_TYPES = frozenset({
    "contact_history",
    "communication_channel",
    "relational_role",
    "explicit_agreement",
    "observed_behavior",
    "relational_cue_conflict",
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

ROLE_NOUNS = (
    "baker",
    "clerk",
    "cook",
    "driver",
    "farmer",
    "gardener",
    "guard",
    "nurse",
    "painter",
    "pilot",
    "teacher",
    "worker",
)

EVERYDAY_OBJECTS = (
    "bag",
    "ball",
    "bell",
    "book",
    "bowl",
    "box",
    "clock",
    "coat",
    "cup",
    "door",
    "drawer",
    "key",
    "lamp",
    "letter",
    "map",
    "mug",
    "note",
    "sign",
    "soup",
    "ticket",
)

LOCATIONS = (
    "alley",
    "attic",
    "bench",
    "cafe",
    "classroom",
    "desk",
    "garden",
    "hallway",
    "kitchen",
    "library",
    "office",
    "park",
    "patio",
    "porch",
    "shelf",
    "shop",
    "station",
    "studio",
    "table",
    "yard",
)

NEUTRAL_EVENTS = (
    "afternoon",
    "dinner",
    "evening",
    "morning",
    "errand",
    "lesson",
    "lunch",
    "meeting",
    "practice",
    "trip",
    "visit",
    "walk",
)

NEGATION_WORDS = re.compile(
    r"\b(no|not|never|nobody|nothing|none|without|cannot|can't|doesn't|don't|won't|isn't|aren't)\b",
    re.I,
)
FORBIDDEN_WORDS = re.compile(r"\b(identical|alike|north|south|east|west)\b", re.I)

# Explicit relational labels checked for verbatim leakage in reverse_diagnostic contexts.
RELATIONAL_LABELS = (
    "stranger",
    "strangers",
    "acquaintance",
    "acquaintances",
    "familiar",
    "unfamiliar",
    "friend",
    "friends",
    "enemy",
    "enemies",
    "rival",
    "rivals",
    "teammate",
    "teammates",
    "opponent",
    "opponents",
    "boss",
    "supervisor",
    "manager",
    "subordinate",
    "mentor",
    "mentee",
    "apprentice",
    "instructor",
    "tutor",
    "caregiver",
    "babysitter",
    "creditor",
    "debtor",
    "lender",
    "borrower",
)

_AGENT_NAME_PATTERN = re.compile(
    r"\b(" + "|".join(re.escape(n) for n in sorted(AGENT_NAMES, key=len, reverse=True)) + r")\b"
)
_ROLE_NOUN_PATTERN = re.compile(
    r"\b(" + "|".join(re.escape(r) for r in sorted(ROLE_NOUNS, key=len, reverse=True)) + r")\b",
    re.I,
)
_LABEL_PATTERN = re.compile(
    r"\b(" + "|".join(re.escape(t) for t in sorted(RELATIONAL_LABELS, key=len, reverse=True)) + r")\b",
    re.I,
)


def validate_catalog() -> None:
    """Validate that controlled vocabularies are non-empty, unique, and disjoint where required."""
    collections = {
        "PLANNED_FAMILIES": PLANNED_FAMILIES,
        "AGENT_NAMES": AGENT_NAMES,
        "ROLE_NOUNS": ROLE_NOUNS,
        "EVERYDAY_OBJECTS": EVERYDAY_OBJECTS,
        "LOCATIONS": LOCATIONS,
        "NEUTRAL_EVENTS": NEUTRAL_EVENTS,
        "RELATIONAL_LABELS": RELATIONAL_LABELS,
    }
    for name, items in collections.items():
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

    overlap = {n.lower() for n in AGENT_NAMES} & {r.lower() for r in ROLE_NOUNS}
    if overlap:
        raise ValueError(f"AGENT_NAMES and ROLE_NOUNS overlap: {sorted(overlap)}")


def detect_agents(text: str) -> list[str]:
    """Detect canonical agent names and role nouns in order of first appearance."""
    matches: list[tuple[int, str]] = []
    seen: set[str] = set()
    for m in _AGENT_NAME_PATTERN.finditer(text):
        matches.append((m.start(), m.group(1)))
    for m in _ROLE_NOUN_PATTERN.finditer(text):
        matches.append((m.start(), m.group(1).lower()))
    matches.sort(key=lambda pair: pair[0])

    ordered: list[str] = []
    for _, label in matches:
        key = label.lower()
        if key not in seen:
            seen.add(key)
            ordered.append(label)
    return ordered


def check_predicate_leaks(row: dict) -> tuple[list[str], list[str]]:
    """Return (hard_errors, soft_warnings) for answer-revealing relational label leaks."""
    hard_errors: list[str] = []
    soft_warnings: list[str] = []
    pid = row.get("pair_id", "<unknown>")

    c_text = f"{row.get('Context1', '')} {row.get('Context2', '')}"
    t_text = f"{row.get('Target1', '')} {row.get('Target2', '')}"
    c_labels = {m.group(1).lower() for m in _LABEL_PATTERN.finditer(c_text)}
    t_labels = {m.group(1).lower() for m in _LABEL_PATTERN.finditer(t_text)}

    if row.get("inference_direction") == "reverse_diagnostic":
        shared = sorted(c_labels & t_labels)
        if shared:
            hard_errors.append(
                f"{pid}: reverse_diagnostic context leaks queried relational label(s) {shared}"
            )
    elif row.get("inference_direction") == "forward":
        shared = sorted(c_labels & t_labels)
        if shared:
            soft_warnings.append(
                f"{pid}: forward target repeats context relational label(s) {shared}"
            )

    return hard_errors, soft_warnings


def agent_inventory(rows: list[dict], *, core_only: bool = True) -> dict:
    """Summarize agent names, roles, settings, queried properties, and context openers across pairs."""
    selected = [r for r in rows if not (core_only and r.get("control"))]
    name_counts: Counter[str] = Counter()
    role_counts: Counter[str] = Counter()
    setting_counts: Counter[str] = Counter()
    property_counts: Counter[str] = Counter()
    strength_counts: Counter[str] = Counter()
    antecedent_counts: Counter[str] = Counter()
    valence_counts: Counter[str] = Counter()
    opener_counts: Counter[str] = Counter()

    name_set = set(AGENT_NAMES)
    role_set = set(ROLE_NOUNS)

    for row in selected:
        first_toks = re.findall(r"[a-z]+", row["Context1"].lower())
        if first_toks:
            opener_counts[first_toks[0]] += 1

        agents = detect_agents(f"{row['Context1']} {row['Context2']}")
        for agent in agents:
            if agent in name_set:
                name_counts[agent] += 1
            elif agent.lower() in role_set:
                role_counts[agent.lower()] += 1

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
        "role_nouns": dict(sorted(role_counts.items(), key=lambda kv: (-kv[1], kv[0]))),
        "settings": dict(sorted(setting_counts.items(), key=lambda kv: (-kv[1], kv[0]))),
        "queried_properties": dict(sorted(property_counts.items(), key=lambda kv: (-kv[1], kv[0]))),
        "inference_strengths": dict(sorted(strength_counts.items(), key=lambda kv: (-kv[1], kv[0]))),
        "antecedent_types": dict(sorted(antecedent_counts.items(), key=lambda kv: (-kv[1], kv[0]))),
        "valence_alignments": dict(sorted(valence_counts.items(), key=lambda kv: (-kv[1], kv[0]))),
        "context_openers": dict(sorted(opener_counts.items(), key=lambda kv: (-kv[1], kv[0]))),
    }
