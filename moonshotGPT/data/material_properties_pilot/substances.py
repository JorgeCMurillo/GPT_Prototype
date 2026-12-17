"""Canonical everyday substance catalog for custom material-properties benchmarks."""
from collections import Counter
import re

MATTER_CLASSES = (
    "rigid_solid",
    "flexible_solid",
    "porous_solid",
    "granular",
    "liquid",
    "gas",
    "aerosol",
    "cross_class",
)

MATERIAL_EVIDENCE_TYPES = (
    "named_substance",
    "anonymous_substance",
    "mixed",
)

SETTINGS = (
    "household",
    "nature",
    "workshop_shipping",
    "street_transit",
    "playground_sport",
)

MIN_PER_SUBCATEGORY = 7

# Canonical deduplicated set list (111 substances, >= 7 per subcategory, zero digits).
SUBSTANCE_SUBCATEGORIES: dict[str, tuple[str, ...]] = {
    # Gases & airborne clouds (20)
    "everyday_gases": (
        "air",
        "breath",
        "oxygen",
        "nitrogen",
        "helium",
        "carbon dioxide",
        "natural gas",
        "propane",
        "butane",
        "perfume vapor",
        "mint scent",
        "cooking aroma",
        "water vapor",
    ),
    "visible_clouds_and_aerosols": (
        "fog",
        "mist",
        "smoke",
        "exhaust",
        "smog",
        "dust cloud",
        "ash cloud",
    ),
    # Liquids (21)
    "clear_runny_liquids": (
        "water",
        "vinegar",
        "rubbing alcohol",
        "apple juice",
        "clear broth",
        "iced tea",
        "cranberry juice",
    ),
    "opaque_runny_liquids": (
        "milk",
        "orange juice",
        "black coffee",
        "black ink",
        "tomato juice",
        "chocolate milk",
        "muddy water",
    ),
    "viscous_oily_liquids": (
        "cooking oil",
        "motor oil",
        "honey",
        "maple syrup",
        "corn syrup",
        "molasses",
        "wet paint",
    ),
    # Granular solids (21)
    "fine_powders": (
        "flour",
        "baking soda",
        "cocoa powder",
        "chalk dust",
        "powdered sugar",
        "cornstarch",
        "ground cinnamon",
    ),
    "medium_grains": (
        "dry sand",
        "table salt",
        "granulated sugar",
        "coffee grounds",
        "sawdust",
        "cornmeal",
        "dry breadcrumbs",
    ),
    "coarse_particulates": (
        "dry rice",
        "dried beans",
        "dried lentils",
        "popcorn kernels",
        "gravel",
        "plastic beads",
        "wood chips",
    ),
    # Solids (46)
    "rigid_brittle_solids": (
        "glass",
        "frosted glass",
        "ceramic",
        "chalk",
        "eggshell",
        "hard candy",
        "dry pasta",
        "slate",
    ),
    "rigid_tough_hard_solids": (
        "steel",
        "iron",
        "aluminum",
        "copper",
        "brass",
        "oak wood",
        "granite",
        "hard plastic",
        "plexiglass",
    ),
    "rigid_porous_solids": (
        "unglazed clay",
        "brick",
        "pumice",
        "dry plaster",
        "sandstone",
        "concrete",
        "charcoal",
    ),
    "soft_yielding_nonporous_solids": (
        "rubber",
        "silicone",
        "soft wax",
        "modeling clay",
        "cold butter",
        "soap bar",
        "putty",
    ),
    "flexible_sheets_films_fabrics": (
        "paper",
        "tissue paper",
        "wax paper",
        "cardboard",
        "aluminum foil",
        "plastic wrap",
        "vinyl tarp",
        "leather",
        "cotton cloth",
        "canvas",
    ),
    "porous_airy_and_screens": (
        "foam sponge",
        "cotton ball",
        "felt",
        "paper towel",
        "coffee filter",
        "cheesecloth",
        "burlap",
        "wire mesh",
    ),
}

SUBCATEGORY_TO_MATTER_CLASS: dict[str, str] = {
    "everyday_gases": "gas",
    "visible_clouds_and_aerosols": "aerosol",
    "clear_runny_liquids": "liquid",
    "opaque_runny_liquids": "liquid",
    "viscous_oily_liquids": "liquid",
    "fine_powders": "granular",
    "medium_grains": "granular",
    "coarse_particulates": "granular",
    "rigid_brittle_solids": "rigid_solid",
    "rigid_tough_hard_solids": "rigid_solid",
    "rigid_porous_solids": "porous_solid",
    "soft_yielding_nonporous_solids": "flexible_solid",
    "flexible_sheets_films_fabrics": "flexible_solid",
    "porous_airy_and_screens": "porous_solid",
}

SUBSTANCE_TO_SUBCATEGORY: dict[str, str] = {
    item: subcat
    for subcat, items in SUBSTANCE_SUBCATEGORIES.items()
    for item in items
}

SUBSTANCE_TO_MATTER_CLASS: dict[str, str] = {
    item: SUBCATEGORY_TO_MATTER_CLASS[subcat]
    for item, subcat in SUBSTANCE_TO_SUBCATEGORY.items()
}

ALL_SUBSTANCES: tuple[str, ...] = tuple(SUBSTANCE_TO_SUBCATEGORY)

# Longest-match regex so multi-word entries (e.g. "muddy water", "chalk dust", "paper towel")
# take precedence over shorter substrings ("water", "chalk", "paper").
_ORDERED_SUBSTANCES = sorted(ALL_SUBSTANCES, key=lambda s: (-len(s.split()), -len(s), s))
_SUBSTANCE_PATTERN = re.compile(
    r"\b(" + "|".join(re.escape(s) for s in _ORDERED_SUBSTANCES) + r")\b",
    re.I,
)
_FORBIDDEN_WORDS = re.compile(r"\b(identical|north|south|east|west)\b", re.I)


def detect_substances(text: str) -> list[str]:
    """Return canonical substances mentioned in `text` (longest-match, deduplicated, ordered)."""
    seen = set()
    found = []
    for match in _SUBSTANCE_PATTERN.finditer(text):
        key = match.group(1).lower()
        if key not in seen:
            seen.add(key)
            found.append(key)
    return found


def substance_inventory(rows: list[dict], *, core_only: bool = True) -> dict:
    """Count canonical substance and subcategory usage across compiled pairs."""
    sub_counts: Counter[str] = Counter()
    subcat_counts: Counter[str] = Counter()
    for row in rows:
        if core_only and row.get("control"):
            continue
        blob = " ".join(row[k] for k in ("Context1", "Context2", "Target1", "Target2"))
        found = detect_substances(blob)
        for item in found:
            sub_counts[item] += 1
            subcat_counts[SUBSTANCE_TO_SUBCATEGORY[item]] += 1
    return {
        "distinct_substances": len(sub_counts),
        "total_catalog_substances": len(ALL_SUBSTANCES),
        "substances": dict(sorted(sub_counts.items())),
        "subcategories": dict(sorted(subcat_counts.items())),
    }


def validate_catalog() -> None:
    """Verify the canonical catalog invariants."""
    seen: set[str] = set()
    for subcat, items in SUBSTANCE_SUBCATEGORIES.items():
        if subcat not in SUBCATEGORY_TO_MATTER_CLASS:
            raise ValueError(f"Subcategory missing matter_class mapping: {subcat}")
        if len(items) < MIN_PER_SUBCATEGORY:
            raise ValueError(
                f"Subcategory {subcat!r} has {len(items)} items; expected >= {MIN_PER_SUBCATEGORY}"
            )
        for item in items:
            if item != item.lower() or item != item.strip():
                raise ValueError(f"Substance must be lowercase and stripped: {item!r}")
            if re.search(r"\d", item):
                raise ValueError(f"Substance contains a digit: {item!r}")
            if _FORBIDDEN_WORDS.search(item):
                raise ValueError(f"Substance contains forbidden word: {item!r}")
            if item in seen:
                raise ValueError(f"Duplicate substance across catalog: {item!r}")
            seen.add(item)
