"""Canonical everyday substance catalog for custom material-dynamics benchmarks.

Extends the locked 111-substance catalog from `material_properties_pilot/substances.py`
with 7 everyday water-soluble solids, 7 everyday immiscible oils, 7 low-melting everyday solids,
7 curing and drying materials, 28 additional everyday metals, woods/fibers, curing binders,
and minerals/synthetics, and 10 flammable everyday liquids (177 substances across 23 balanced subcategories).
"""
from collections import Counter
import re

from data.material_properties_pilot import substances as _base

MATTER_CLASSES = _base.MATTER_CLASSES
MATERIAL_EVIDENCE_TYPES = _base.MATERIAL_EVIDENCE_TYPES
SETTINGS = _base.SETTINGS
MIN_PER_SUBCATEGORY = _base.MIN_PER_SUBCATEGORY

SUBSTANCE_SUBCATEGORIES: dict[str, tuple[str, ...]] = {
    **_base.SUBSTANCE_SUBCATEGORIES,
    "everyday_soluble_solids": (
        "brown sugar",
        "sugar cube",
        "rock salt",
        "instant coffee",
        "drink mix",
        "bath salts",
        "cotton candy",
    ),
    "everyday_immiscible_oils": (
        "olive oil",
        "baby oil",
        "mineral oil",
        "sesame oil",
        "peanut oil",
        "melted butter",
        "paint thinner",
    ),
    "low_melting_everyday_solids": (
        "chocolate",
        "candle wax",
        "crayon",
        "cheese",
        "margarine",
        "lip balm",
        "caramel",
    ),
    "curing_and_drying_materials": (
        "white glue",
        "play dough",
        "nail polish",
        "fresh bread",
        "mud",
        "frosting",
        "caulk",
    ),
    "additional_everyday_metals": (
        "silver",
        "gold",
        "stainless steel",
        "bronze",
        "cast iron",
        "tin",
        "titanium",
    ),
    "additional_woods_and_plant_fibers": (
        "pine wood",
        "plywood",
        "bamboo",
        "cork",
        "linen",
        "wool",
        "straw",
    ),
    "additional_curing_and_building_binders": (
        "epoxy",
        "super glue",
        "wood glue",
        "wet mortar",
        "wet cement",
        "varnish",
        "shellac",
    ),
    "additional_minerals_and_synthetics": (
        "marble",
        "porcelain",
        "terracotta",
        "quartz",
        "nylon",
        "acrylic",
        "fiberglass",
    ),
    "flammable_everyday_liquids": (
        "gasoline",
        "kerosene",
        "lighter fluid",
        "lamp oil",
        "acetone",
        "ethanol",
        "turpentine",
        "diesel",
        "camping fuel",
        "mineral spirits",
    ),
}

SUBCATEGORY_TO_MATTER_CLASS: dict[str, str] = {
    **_base.SUBCATEGORY_TO_MATTER_CLASS,
    "everyday_soluble_solids": "granular",
    "everyday_immiscible_oils": "liquid",
    "low_melting_everyday_solids": "flexible_solid",
    "curing_and_drying_materials": "flexible_solid",
    "additional_everyday_metals": "rigid_solid",
    "additional_woods_and_plant_fibers": "porous_solid",
    "additional_curing_and_building_binders": "flexible_solid",
    "additional_minerals_and_synthetics": "rigid_solid",
    "flammable_everyday_liquids": "liquid",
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

# Longest-match regex so multi-word entries (e.g. "brown sugar", "instant coffee")
# take precedence over shorter substrings ("coffee", "sugar").
_ORDERED_SUBSTANCES = sorted(ALL_SUBSTANCES, key=lambda s: (-len(s.split()), -len(s), s))
_SUBSTANCE_PATTERN = re.compile(
    r"\b(" + "|".join(re.escape(s) for s in _ORDERED_SUBSTANCES) + r")\b",
    re.I,
)
_FORBIDDEN_WORDS = _base._FORBIDDEN_WORDS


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
    """Verify the extended canonical catalog invariants."""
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
