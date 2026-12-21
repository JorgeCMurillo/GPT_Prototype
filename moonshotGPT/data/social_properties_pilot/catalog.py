"""Canonical agent names, roles, settings, and predicate checks for social properties."""
from collections import Counter
import re

PLANNED_FAMILIES = (
    "social_engagement_and_assertiveness",
    "warmth_temperament_and_prosociality",
    "integrity_and_humility",
    "reliability_and_discretion",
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
    "sociability",
    "social_boldness",
    "assertiveness",
    "warmth",
    "temperament",
    "prosociality",
    "honesty",
    "fairness",
    "modesty",
    "dependability",
    "discretion",
    "stewardship",
    "social_behavior",
})

ANTECEDENT_TYPES = frozenset({
    "trait_disposition",
    "habitual_conduct",
    "social_cue_conflict",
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

# Trait adjectives checked for verbatim leakage in reverse_diagnostic contexts.
TRAIT_ADJECTIVES = (
    "sociable",
    "solitary",
    "outgoing",
    "reserved",
    "introverted",
    "extroverted",
    "confident",
    "shy",
    "bold",
    "timid",
    "bashful",
    "self-assured",
    "assertive",
    "deferential",
    "dominant",
    "submissive",
    "outspoken",
    "compliant",
    "gregarious",
    "reclusive",
    "meek",
    "withdrawn",
    "warm",
    "welcoming",
    "affectionate",
    "cordial",
    "cold",
    "aloof",
    "distant",
    "chilly",
    "friendly",
    "kind",
    "gentle",
    "good-natured",
    "hostile",
    "abrasive",
    "harsh",
    "mean",
    "patient",
    "even-tempered",
    "tolerant",
    "unhurried",
    "impatient",
    "short-tempered",
    "irritable",
    "hot-tempered",
    "forgiving",
    "gracious",
    "understanding",
    "merciful",
    "resentful",
    "vindictive",
    "unforgiving",
    "bitter",
    "generous",
    "giving",
    "charitable",
    "openhanded",
    "stingy",
    "greedy",
    "miserly",
    "selfish",
    "helpful",
    "selfless",
    "altruistic",
    "accommodating",
    "unhelpful",
    "self-centered",
    "inconsiderate",
    "honest",
    "truthful",
    "forthright",
    "straightforward",
    "dishonest",
    "deceitful",
    "deceptive",
    "untruthful",
    "sincere",
    "candid",
    "genuine",
    "frank",
    "insincere",
    "manipulative",
    "two-faced",
    "scheming",
    "fair",
    "principled",
    "ethical",
    "impartial",
    "equitable",
    "unfair",
    "corrupt",
    "unscrupulous",
    "biased",
    "crooked",
    "modest",
    "humble",
    "unassuming",
    "grounded",
    "boastful",
    "arrogant",
    "vain",
    "entitled",
    "pompous",
    "dependable",
    "reliable",
    "punctual",
    "steadfast",
    "committed",
    "unreliable",
    "flaky",
    "tardy",
    "inconsistent",
    "undependable",
    "discreet",
    "trustworthy",
    "tight-lipped",
    "guarded",
    "indiscreet",
    "untrustworthy",
    "gossipy",
    "loose-lipped",
    "responsible",
    "careful",
    "conscientious",
    "diligent",
    "irresponsible",
    "careless",
    "negligent",
    "reckless",
)

_AGENT_NAME_PATTERN = re.compile(
    r"\b(" + "|".join(re.escape(n) for n in sorted(AGENT_NAMES, key=len, reverse=True)) + r")\b"
)
_ROLE_NOUN_PATTERN = re.compile(
    r"\b(" + "|".join(re.escape(r) for r in sorted(ROLE_NOUNS, key=len, reverse=True)) + r")\b",
    re.I,
)
_TRAIT_PATTERN = re.compile(
    r"\b(" + "|".join(re.escape(t) for t in sorted(TRAIT_ADJECTIVES, key=len, reverse=True)) + r")\b",
    re.I,
)

# Synonym groups for soft forward-leak warnings when a target repeats a trait cue.
_FORWARD_TRAIT_SYNONYMS = {
    "sociable": ("sociable", "outgoing", "extroverted", "gregarious"),
    "solitary": ("solitary", "introverted", "reserved", "reclusive", "withdrawn"),
    "confident": ("confident", "bold", "self-assured"),
    "shy": ("shy", "timid", "bashful"),
    "assertive": ("assertive", "dominant", "outspoken"),
    "deferential": ("deferential", "submissive", "compliant", "meek"),
    "warm": ("warm", "welcoming", "affectionate", "cordial"),
    "cold": ("cold", "aloof", "distant", "chilly"),
    "friendly": ("friendly", "kind", "gentle", "good-natured"),
    "hostile": ("hostile", "abrasive", "harsh", "mean"),
    "patient": ("patient", "even-tempered", "tolerant", "unhurried"),
    "impatient": ("impatient", "short-tempered", "irritable", "hot-tempered"),
    "forgiving": ("forgiving", "gracious", "understanding", "merciful"),
    "resentful": ("resentful", "vindictive", "unforgiving", "bitter"),
    "generous": ("generous", "giving", "charitable", "openhanded"),
    "stingy": ("stingy", "greedy", "miserly", "selfish"),
    "helpful": ("helpful", "selfless", "altruistic", "accommodating"),
    "unhelpful": ("unhelpful", "self-centered", "inconsiderate", "selfish"),
    "honest": ("honest", "truthful", "forthright", "straightforward"),
    "dishonest": ("dishonest", "deceitful", "deceptive", "untruthful"),
    "sincere": ("sincere", "candid", "genuine", "frank"),
    "insincere": ("insincere", "manipulative", "two-faced", "scheming"),
    "fair": ("fair", "principled", "ethical", "impartial", "equitable"),
    "unfair": ("unfair", "corrupt", "unscrupulous", "biased", "crooked"),
    "modest": ("modest", "humble", "unassuming", "grounded"),
    "boastful": ("boastful", "arrogant", "vain", "entitled", "pompous"),
    "dependable": ("dependable", "reliable", "punctual", "steadfast", "committed"),
    "unreliable": ("unreliable", "flaky", "tardy", "inconsistent", "undependable"),
    "discreet": ("discreet", "trustworthy", "tight-lipped", "guarded"),
    "indiscreet": ("indiscreet", "untrustworthy", "gossipy", "loose-lipped"),
    "responsible": ("responsible", "careful", "conscientious", "diligent"),
    "irresponsible": ("irresponsible", "careless", "negligent", "reckless"),
}


def validate_catalog() -> None:
    """Validate that controlled vocabularies are non-empty, unique, and disjoint where required."""
    collections = {
        "PLANNED_FAMILIES": PLANNED_FAMILIES,
        "AGENT_NAMES": AGENT_NAMES,
        "ROLE_NOUNS": ROLE_NOUNS,
        "EVERYDAY_OBJECTS": EVERYDAY_OBJECTS,
        "LOCATIONS": LOCATIONS,
        "NEUTRAL_EVENTS": NEUTRAL_EVENTS,
        "TRAIT_ADJECTIVES": TRAIT_ADJECTIVES,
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
    """Return (hard_errors, soft_warnings) for answer-revealing trait or synonym leaks."""
    hard_errors: list[str] = []
    soft_warnings: list[str] = []
    pid = row.get("pair_id", "<unknown>")

    c_text = f"{row.get('Context1', '')} {row.get('Context2', '')}"
    t_text = f"{row.get('Target1', '')} {row.get('Target2', '')}"
    c_traits = {m.group(1).lower() for m in _TRAIT_PATTERN.finditer(c_text)}
    t_traits = {m.group(1).lower() for m in _TRAIT_PATTERN.finditer(t_text)}

    if row.get("inference_direction") == "reverse_diagnostic":
        # Check exact overlap and morphological negation overlap (e.g., unassertive, unsociable).
        shared = sorted(c_traits & t_traits)
        if shared:
            hard_errors.append(
                f"{pid}: reverse_diagnostic context leaks queried trait(s) {shared}"
            )
        else:
            c_lower = c_text.lower()
            for tr in sorted(t_traits):
                if re.search(rf"\b(?:un|non-?){re.escape(tr)}\b", c_lower):
                    hard_errors.append(
                        f"{pid}: reverse_diagnostic context leaks negated trait 'un/non-{tr}'"
                    )
    elif row.get("inference_direction") == "forward":
        shared = sorted(c_traits & t_traits)
        if shared:
            soft_warnings.append(
                f"{pid}: forward target repeats context trait word(s) {shared}"
            )
        else:
            for c_tr in sorted(c_traits):
                for group in _FORWARD_TRAIT_SYNONYMS.values():
                    if c_tr in group:
                        leaked = sorted(t_traits & set(group))
                        if leaked:
                            soft_warnings.append(
                                f"{pid}: forward target uses trait synonym(s) {leaked} matching context {c_tr!r}"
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
