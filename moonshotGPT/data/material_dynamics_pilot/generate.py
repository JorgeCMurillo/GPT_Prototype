#!/usr/bin/env python3
"""Compile custom material-dynamics Markdown drafts and advisory review labels."""
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import re
import sys

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from data.material_dynamics_pilot import controls
from data.material_properties_pilot import substances
from data.physical_dynamics_pilot import review_labels
from data.physical_heuristic_audit.action_verbs import action_verb_inventory, load_nlp
from data.physical_relations_pilot import report as rel_report

VERSION = "material_dynamics_v0_1"
DOMAIN = "material-dynamics"
CATEGORY = "material_dynamics"
ROOT = Path(__file__).resolve().parent
OUT = ROOT / "generated"
LABELS = ROOT / "review_labels.csv"

MAX_CONTEXT_WORDS = 20
MAX_CONTEXT_WORD_DIFF = 2
MAX_TARGET_WORDS = 12
MAX_TARGET_WORD_DIFF = 2

PLANNED_FAMILIES = (
    "flow_pouring_and_clogging",
    "mixing_dissolving_and_settling",
    "thermal_conduction_and_heat_response",
    "drying_curing_and_environmental_aging",
    "combustion_charring_and_fire_resistance",
)
FAMILIES = PLANNED_FAMILIES

CONTROL_FIELDS = (
    "context_voice",
    "target_form",
    "synonym_predicate",
    "target_synonym",
    "target_polarity",
    "mention_order",
    "clause_order",
    "cue_alignment",
    "tense",
)

EXTRA_TAG_FIELDS = (
    "setting",
    "matter_class",
    "material_evidence",
    "supplement",
    *controls.GRID_FIELDS,
)

HIERARCHY_LEVELS = (
    "category",
    "family",
    "skill_id",
    "subscenario_id",
    "scenario_group_id",
    "contrast_design_id",
    "pair_id",
)

DISSOCIATION_SKILLS = {
    "flow_and_clogging_dissociation",
    "mixing_and_settling_dissociation",
    "thermal_material_dissociation",
    "aging_and_curing_dissociation",
    "combustion_and_fire_dissociation",
}

NEGATION_WORDS = re.compile(
    r"\b(no|not|never|nobody|nothing|none|without|cannot|can't|doesn't|don't|won't|isn't|aren't)\b",
    re.I,
)
FORBIDDEN_WORDS = re.compile(r"\b(identical|north|south|east|west)\b", re.I)

# Abstract spatial, measure, weather, or generic nouns excluded from physical prop counts
# (canonical substances from substances.py are masked by span before noun extraction).
NON_PROP_NOUNS = frozenset({
    "amount", "base", "bit", "blue", "bottom", "brown", "center", "color",
    "content", "corner", "dampness", "downpour", "drop", "edge", "end",
    "finger", "form", "gas", "gold", "grain", "gray", "green", "grip", "grit",
    "hand", "height", "inside", "interior", "item", "layer", "level", "liquid",
    "load", "lump", "mass", "material", "measure", "middle", "moisture",
    "mound", "neck", "odor", "opening", "outside", "palm", "part", "particle",
    "pile", "pinch", "pore", "portion", "pour", "powder", "pressure", "puddle",
    "puff", "rain", "raindrop", "red", "rim", "sample", "scent", "scoop",
    "shape", "side", "size", "slant", "solid", "space", "speck", "spill",
    "splash", "spot", "state", "steam", "substance", "surface", "tan", "thumb",
    "time", "tip", "top", "vapor", "volume", "wall", "way", "weight",
    "wetness", "wisp", "worker",
})


def prop_inventory(rows: list[dict], *, core_only: bool = True) -> dict:
    """Track recurring non-substance props, actors, and context openers across scenes."""
    nlp = load_nlp()
    selected = [r for r in rows if not (core_only and r.get("control"))]
    texts = list({r[f"Context{i}"] for r in selected for i in ("1", "2")})
    docs = dict(zip(texts, nlp.pipe(texts)))

    prop_counts: Counter[str] = Counter()
    actor_counts: Counter[str] = Counter()
    opener_counts: Counter[str] = Counter()

    for row in selected:
        first_toks = re.findall(r"[a-z]+", row["Context1"].lower())
        if first_toks:
            opener_counts[first_toks[0]] += 1

        pair_props: set[str] = set()
        pair_actors: set[str] = set()
        for i in ("1", "2"):
            text = row[f"Context{i}"]
            sub_spans = [m.span() for m in substances._SUBSTANCE_PATTERN.finditer(text)]
            doc = docs[text]
            for tok in doc:
                if any(s <= tok.idx < e for s, e in sub_spans):
                    continue
                lemma = tok.lemma_.lower()
                if not lemma.isalpha() or lemma in NON_PROP_NOUNS:
                    continue
                if tok.pos_ == "PROPN" and tok.text[0].isupper() and tok.i > 0:
                    pair_actors.add(lemma)
                elif tok.pos_ == "PROPN" and tok.text[0].isupper() and tok.i == 0 and tok.dep_ in ("nsubj", "nsubjpass"):
                    pair_actors.add(lemma)
                elif tok.pos_ in ("NOUN", "PROPN"):
                    pair_props.add(lemma)
        for p in pair_props:
            prop_counts[p] += 1
        for a in pair_actors:
            actor_counts[a] += 1

    return {
        "distinct_props": len(prop_counts),
        "props": dict(sorted(prop_counts.items(), key=lambda kv: (-kv[1], kv[0]))),
        "actors": dict(sorted(actor_counts.items(), key=lambda kv: (-kv[1], kv[0]))),
        "context_openers": dict(sorted(opener_counts.items(), key=lambda kv: (-kv[1], kv[0]))),
    }


def draft_path(family: str) -> Path:
    return ROOT / family / f"{family}_v0_1_draft.md"


def declared_pair_count(family: str) -> int:
    path = draft_path(family)
    if not path.is_file():
        return 0
    first_line = path.read_text(encoding="utf-8").splitlines()[0]
    m = re.search(r"\((\d+) pairs", first_line)
    if not m:
        raise ValueError(f"{family}: missing declared pair count in title line")
    return int(m.group(1))


def active_families() -> tuple[str, ...]:
    """Return planned families that currently have authored pairs in their draft."""
    return tuple(fam for fam in PLANNED_FAMILIES if declared_pair_count(fam) > 0)


def _word_bag(text: str) -> Counter:
    return Counter(re.findall(r"[a-z]+", text.lower()))


def _derive_context_diff(design: str) -> str:
    if "variable_swap" in design or "role_swap" in design:
        return "variable swap"
    if "antonym" in design:
        return "antonym"
    if "negation" in design:
        return "negation"
    return "other"


def _derive_target_diff(design: str) -> str:
    if "variable_swap" in design:
        return "variable swap"
    return "concept swap"


def _derive_manipulation(design: str) -> str:
    return design.split("__")[0] if "__" in design else design


def _derive_cue_design(skill_id: str, meta: dict) -> str:
    if "cue_alignment" in meta or skill_id in DISSOCIATION_SKILLS:
        return "crossed_dimensions"
    return "none"


def read_labels(path: Path = LABELS) -> dict:
    if not path.is_file():
        return {}
    return review_labels.read_labels(path)


def parse_draft_text(family: str, text: str, labels: dict | None = None):
    """Parse Markdown draft text for one family into structured rows."""
    if labels is None:
        labels = read_labels()
    lines = text.splitlines()
    if not lines:
        raise ValueError(f"{family}: empty draft")
    declared_m = re.search(r"\((\d+) pairs", lines[0])
    if not declared_m:
        raise ValueError(f"{family}: missing declared pair count in title line")
    declared = int(declared_m.group(1))

    skill_descriptions: dict[str, str] = {}
    subscenario_desc: dict[str, str] = {}
    rows: list[dict] = []
    skill: str | None = None

    sections = re.split(r"(?=^## Skill \d+:|^### Sub-scenario |^### [A-Z]{2}\d+[a-z] )", text, flags=re.M)
    for section in sections:
        if not section.strip():
            continue
        heading = section.splitlines()[0]
        if heading.startswith("## Skill "):
            m_skill = re.search(r"`([^`]+)`", heading)
            if not m_skill:
                raise ValueError(f"{family}: malformed skill heading: {heading}")
            skill = m_skill.group(1)
            m_def = re.search(r"^\*Plain definition:\s*(.+?)\*\s*$", section, re.M)
            skill_descriptions[skill] = m_def.group(1).strip() if m_def else ""
            continue
        if heading.startswith("### Sub-scenario "):
            m_sub = re.search(r"`([^`]+)`", heading)
            m_goal = re.search(r"^\*Plain goal:\s*(.+?)\*\s*$", section, re.M)
            if m_sub and m_goal:
                subscenario_desc[m_sub.group(1)] = m_goal.group(1).strip()
            continue
        if not re.match(r"^### [A-Z]{2}\d+[a-z] ", heading):
            continue

        pid = heading.split()[1]
        tokens = re.findall(r"`([^`]+)`", heading)
        positional = [t for t in tokens if "=" not in t]
        if len(positional) != 4:
            raise ValueError(f"{family}/{pid}: expected 4 positional metadata fields, got {positional}")
        sub, scene, design, direction = positional
        meta: dict[str, str] = {}
        for t in tokens:
            if "=" in t:
                k, v = t.split("=", 1)
                k = k.strip()
                if k in meta:
                    raise ValueError(f"{pid}: duplicate metadata field {k}")
                meta[k] = v.strip()

        fields = dict(re.findall(r"^- \*\*([CT][12]|Notes):\*\* (.+)$", section, re.M))
        if not skill or set(("C1", "C2", "T1", "T2", "Notes")) - set(fields):
            raise ValueError(f"{family}/{pid}: missing required C1/C2/T1/T2/Notes fields")

        c1, c2, t1, t2, note = (fields[k].strip() for k in ("C1", "C2", "T1", "T2", "Notes"))
        wc1, wc2, wt1, wt2 = (len(s.split()) for s in (c1, c2, t1, t2))

        row = {
            "pair_id": pid,
            "Domain": DOMAIN,
            "version": VERSION,
            "category": CATEGORY,
            "family": family,
            "skill_id": skill,
            "subscenario_id": sub,
            "scenario_group_id": scene,
            "scene_cluster_id": scene,
            "contrast_design_id": design,
            "Context1": c1,
            "Context2": c2,
            "Target1": t1,
            "Target2": t2,
            "correct_target_for_context1": "Target1",
            "correct_target_for_context2": "Target2",
            "ContextDiff": _derive_context_diff(design),
            "TargetDiff": _derive_target_diff(design),
            "context_manipulation": _derive_manipulation(design),
            "inference_direction": direction,
            "evidence_type": "nonnumeric",
            "polarity_id": "negated" if meta.get("target_form") == "negated" else "affirmative",
            "context1_words": wc1,
            "context2_words": wc2,
            "target1_words": wt1,
            "target2_words": wt2,
            "review_note": note,
            "reasoning_type": "material_dynamics_dissociation" if skill in DISSOCIATION_SKILLS else "material_dynamics",
            "cue_design": _derive_cue_design(skill, meta),
            "substances_detected": substances.detect_substances(f"{c1} {c2} {t1} {t2}"),
        }

        if "tier" in meta:
            row["tier"] = meta["tier"]
        if "control" in meta:
            row["control"] = meta["control"]
        for field in CONTROL_FIELDS:
            if field in meta:
                row[field] = meta[field]
        for field in EXTRA_TAG_FIELDS:
            if field in meta:
                row[field] = meta[field]
        if "matched" in meta:
            matched_list = [x.strip() for x in meta["matched"].split(",") if x.strip()]
            row["matched"] = meta["matched"]
            if len(matched_list) == 1:
                row["matched_pair_id"] = matched_list[0]
            else:
                row["matched_pair_ids"] = matched_list

        review_labels.annotate(row, labels)
        rows.append(row)

    if len(rows) != declared or len(rows) != text.count("**C1:**"):
        raise ValueError(f"{family}: parsed {len(rows)} pairs, header says {declared}")

    _attach_parents(rows)
    return rows, skill_descriptions, subscenario_desc


def parse_family_draft(family: str):
    """Parse one family draft file from disk and return rows, descriptions, and SHA-256 digest."""
    path = draft_path(family)
    raw_bytes = path.read_bytes()
    rows, skill_descriptions, subscenario_desc = parse_draft_text(
        family, raw_bytes.decode("utf-8"), read_labels()
    )
    return rows, skill_descriptions, subscenario_desc, hashlib.sha256(raw_bytes).hexdigest()


def _attach_parents(rows: list[dict]) -> None:
    index = {r["pair_id"]: r for r in rows}
    for row in rows:
        matched_raw = row.get("matched", "")
        linked_ids = [x.strip() for x in matched_raw.split(",") if x.strip()]
        for lid in linked_ids:
            if lid not in index:
                raise ValueError(f"{row['pair_id']}: broken matched reference {lid!r}")
        linked = [index[x] for x in linked_ids]
        if row.get("control"):
            parents = [
                r for r in linked
                if not r.get("control") and r["scenario_group_id"] == row["scenario_group_id"]
            ]
            if len(parents) != 1:
                raise ValueError(f"{row['pair_id']}: expected 1 same-scene non-control parent, got {len(parents)}")
            row["parent_pair_id"] = parents[0]["pair_id"]


def validate(rows: list[dict]) -> dict[str, float]:
    """Validate compiled material-dynamics rows for schema, length caps, word-bag invariants, links, and weights."""
    substances.validate_catalog()
    if not rows:
        raise ValueError("Empty dataset")

    seen_ids: set[str] = set()
    seen_quads: set[tuple[str, str, str, str]] = set()
    index = {r["pair_id"]: r for r in rows}

    for row in rows:
        pid = row["pair_id"]
        if pid in seen_ids:
            raise ValueError(f"Duplicate pair_id: {pid}")
        seen_ids.add(pid)

        if [row["correct_target_for_context1"], row["correct_target_for_context2"]] != ["Target1", "Target2"]:
            raise ValueError(f"{pid}: gold targets must align C1->Target1 and C2->Target2")
        c1, c2, t1, t2 = row["Context1"], row["Context2"], row["Target1"], row["Target2"]
        if not all((c1, c2, t1, t2)) or c1 == c2 or t1 == t2:
            raise ValueError(f"{pid}: empty or identical contexts/targets")
        quad = (c1, c2, t1, t2)
        if quad in seen_quads:
            raise ValueError(f"{pid}: duplicate (C1, C2, T1, T2) tuple")
        seen_quads.add(quad)

        wc1, wc2, wt1, wt2 = (len(s.split()) for s in (c1, c2, t1, t2))
        if (wc1, wc2, wt1, wt2) != (
            row["context1_words"], row["context2_words"], row["target1_words"], row["target2_words"]
        ):
            raise ValueError(f"{pid}: stored word counts do not match text")
        if wc1 > MAX_CONTEXT_WORDS or wc2 > MAX_CONTEXT_WORDS or abs(wc1 - wc2) > MAX_CONTEXT_WORD_DIFF:
            raise ValueError(f"{pid}: context length cap exceeded ({wc1}, {wc2})")
        if wt1 > MAX_TARGET_WORDS or wt2 > MAX_TARGET_WORDS or abs(wt1 - wt2) > MAX_TARGET_WORD_DIFF:
            raise ValueError(f"{pid}: target length cap exceeded ({wt1}, {wt2})")

        m_note = re.match(r"(\d+)w / (\d+)w; (\d+)w / (\d+)w\.", row["review_note"])
        if not m_note or tuple(map(int, m_note.groups())) != (wc1, wc2, wt1, wt2):
            raise ValueError(f"{pid}: review_note word counts mismatch actual {(wc1, wc2, wt1, wt2)}")

        full_text = f"{c1} {c2} {t1} {t2}"
        if re.search(r"\d", full_text):
            raise ValueError(f"{pid}: unexpected digit in text")
        if FORBIDDEN_WORDS.search(full_text):
            raise ValueError(f"{pid}: forbidden word (identical or cardinal direction) in text")

        if row["inference_direction"] not in ("forward", "reverse_diagnostic"):
            raise ValueError(f"{pid}: invalid inference_direction {row['inference_direction']!r}")
        if row["inference_status"] != review_labels.STATUSES.get(row.get("review_grade")):
            raise ValueError(f"{pid}: inconsistent review grade and inference status")

        if row.get("matter_class") not in substances.MATTER_CLASSES:
            raise ValueError(f"{pid}: missing or invalid matter_class {row.get('matter_class')!r}")
        if row.get("material_evidence") not in substances.MATERIAL_EVIDENCE_TYPES:
            raise ValueError(f"{pid}: missing or invalid material_evidence {row.get('material_evidence')!r}")
        if row.get("setting") and row["setting"] not in substances.SETTINGS:
            raise ValueError(f"{pid}: invalid setting {row['setting']!r}")

        if row["contrast_design_id"] == "role_swap__variable_swap":
            if _word_bag(c1) != _word_bag(c2):
                raise ValueError(f"{pid}: context word-bag mismatch on role_swap__variable_swap")

    by_family: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_family[row["family"]].append(row)
    for fam_rows in by_family.values():
        checked = [dict(r) for r in fam_rows]
        _attach_parents(checked)
        for row, expected in zip(fam_rows, checked):
            if row.get("parent_pair_id") != expected.get("parent_pair_id"):
                raise ValueError(f"{row['pair_id']}: parent differs from matched reference")

    for row in rows:
        ctrl = row.get("control")
        if not ctrl:
            continue
        pid = row["pair_id"]
        parent = index[row["parent_pair_id"]]
        if ctrl in ("mention_order", "clause_order"):
            if (row["Target1"], row["Target2"]) != (parent["Target1"], parent["Target2"]):
                raise ValueError(f"{pid}: {ctrl} must hold targets identical to {parent['pair_id']}")
            for k in ("Context1", "Context2"):
                if _word_bag(row[k]) != _word_bag(parent[k]):
                    raise ValueError(f"{pid}: {ctrl} {k} word bag differs from {parent['pair_id']}")
        elif ctrl in ("context_voice", "synonym_predicate"):
            if (row["Target1"], row["Target2"]) != (parent["Target1"], parent["Target2"]):
                raise ValueError(f"{pid}: {ctrl} must hold targets identical to {parent['pair_id']}")
        elif ctrl in ("target_polarity", "target_synonym", "target_form"):
            if (row["Context1"], row["Context2"]) != (parent["Context1"], parent["Context2"]):
                raise ValueError(f"{pid}: {ctrl} must hold contexts identical to {parent['pair_id']}")
            if ctrl == "target_form" and row.get("target_form") == "negated":
                if NEGATION_WORDS.search(f"{row['Context1']} {row['Context2']}"):
                    raise ValueError(f"{pid}: negated target paired with negation in context")

    controls.grids(rows)
    for row in rows:
        if row.get("matched") and not row.get("control") and not row.get("grid"):
            raise ValueError(f"{row['pair_id']}: matched core pair missing its grid")

    weights = rel_report.hierarchical_weights(rows, HIERARCHY_LEVELS)
    if not math.isclose(math.fsum(weights.values()), 1.0, rel_tol=1e-9, abs_tol=1e-9):
        raise ValueError("Hierarchical weights do not sum to 1.0")
    return weights


def render_review(rows: list[dict], title: str, skill_descriptions: dict, families_order: tuple[str, ...]) -> str:
    """Render a human-readable review.md summarizing weights and every compiled pair."""
    by_family = {f: [r for r in rows if r["family"] == f] for f in families_order if any(r["family"] == f for r in rows)}
    weights = rel_report.hierarchical_weights(rows, HIERARCHY_LEVELS)
    lines = [
        f"# {title}",
        "",
        f"Compiled release `{VERSION}` containing **{len(rows)} pairs** across "
        f"**{len(by_family)} {'family' if len(by_family) == 1 else 'families'}**, "
        f"**{len({r['skill_id'] for r in rows})} skills**, "
        f"**{len({r['subscenario_id'] for r in rows})} sub-scenarios**, and "
        f"**{len({r['scenario_group_id'] for r in rows})} scenes**.",
        "",
        "Context1 supports Target1; Context2 supports Target2.",
        "",
        "## Family & skill weighting",
        "",
        "Equal family weight -> equal skills within family -> equal sub-scenarios within skill -> "
        "equal scenes within sub-scenario -> equal contrast designs within scene -> equal paired variants within design.",
        "",
        "| Family | Skill | Sub-scenarios | Scenes | Pairs (core + ctrl) | Share of score |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for fam, frows in by_family.items():
        for sk in dict.fromkeys(r["skill_id"] for r in frows):
            srows = [r for r in frows if r["skill_id"] == sk]
            ctrl_n = sum(1 for r in srows if r.get("control"))
            core_n = len(srows) - ctrl_n
            share = math.fsum(weights[r["pair_id"]] for r in srows)
            lines.append(
                f"| `{fam}` | `{sk}` | {len({r['subscenario_id'] for r in srows})} | "
                f"{len({r['scenario_group_id'] for r in srows})} | "
                f"{len(srows)} ({core_n} + {ctrl_n}) | {share:.2%} |"
            )
    lines.append("")

    for fam, frows in by_family.items():
        lines += [f"## Family: `{fam}` ({len({r['scenario_group_id'] for r in frows})} scenes, {len(frows)} pairs)", ""]
        for row in frows:
            meta_parts = [
                f"skill=`{row['skill_id']}`",
                f"sub=`{row['subscenario_id']}`",
                f"`{row['scenario_group_id']}`",
                f"design=`{row['contrast_design_id']}`",
                f"dir=`{row['inference_direction']}`",
                f"review=`{row['review_grade'] or 'unreviewed'}`",
                f"words=C:{row['context1_words']}/{row['context2_words']}, T:{row['target1_words']}/{row['target2_words']}",
            ]
            if "tier" in row:
                meta_parts.append(f"tier=`{row['tier']}`")
            if "control" in row:
                meta_parts.append(f"control=`{row['control']}`")
            for k in (*CONTROL_FIELDS, *EXTRA_TAG_FIELDS):
                if k in row:
                    meta_parts.append(f"{k}=`{row[k]}`")
            if "matched_pair_id" in row:
                meta_parts.append(f"matched=`{row['matched_pair_id']}`")
            elif "matched_pair_ids" in row:
                meta_parts.append(f"matched=`{', '.join(row['matched_pair_ids'])}`")
            if "parent_pair_id" in row:
                meta_parts.append(f"parent=`{row['parent_pair_id']}`")

            lines += [
                f"### {row['pair_id']} ({' | '.join(meta_parts)})",
                "",
                f"**Context1:** {row['Context1']}",
                "",
                f"**Context2:** {row['Context2']}",
                "",
                f"**Target1:** {row['Target1']}",
                "",
                f"**Target2:** {row['Target2']}",
                "",
                f"Review: {row['review_note']}",
                "",
            ]
    return "\n".join(lines)


def write_release(
    out_dir: Path,
    rows: list[dict],
    title: str,
    skill_descriptions: dict,
    source_hashes: dict,
    families_order: tuple[str, ...],
) -> dict:
    weights = validate(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    (out_dir / "pairs.jsonl").write_text(payload, encoding="utf-8")
    (out_dir / "review.md").write_text(
        render_review(rows, title, skill_descriptions, families_order), encoding="utf-8"
    )

    skills_meta = {}
    for sk in dict.fromkeys(r["skill_id"] for r in rows):
        srows = [r for r in rows if r["skill_id"] == sk]
        skills_meta[sk] = {
            "description": skill_descriptions.get(sk, ""),
            "subscenarios": len({r["subscenario_id"] for r in srows}),
            "scenes": len({r["scenario_group_id"] for r in srows}),
            "pairs": len(srows),
            "core_pairs": sum(1 for r in srows if not r.get("control")),
            "control_pairs": sum(1 for r in srows if r.get("control")),
            "weight_share": round(math.fsum(weights[r["pair_id"]] for r in srows), 8),
        }

    subscenario_verbs = {}
    for sub in dict.fromkeys(r["subscenario_id"] for r in rows):
        sub_rows = [r for r in rows if r["subscenario_id"] == sub]
        ctx_v = action_verb_inventory(sub_rows, core_only=True, field="Context")
        tgt_v = action_verb_inventory(sub_rows, core_only=True, field="Target")
        subscenario_verbs[sub] = {
            "core_pairs": sum(1 for r in sub_rows if not r.get("control")),
            "distinct_context_verbs": len(ctx_v),
            "distinct_target_verbs": len(tgt_v),
            "target_verbs": tgt_v,
        }

    manifest = {
        "version": VERSION,
        "domain": DOMAIN,
        "category": CATEGORY,
        "families": list(dict.fromkeys(r["family"] for r in rows)),
        "pairs": len(rows),
        "core_pairs": sum(1 for r in rows if not r.get("control")),
        "control_pairs": sum(1 for r in rows if r.get("control")),
        "skills": len(skills_meta),
        "subscenarios": len({r["subscenario_id"] for r in rows}),
        "scenes": len({r["scenario_group_id"] for r in rows}),
        "matter_classes": dict(sorted(Counter(r["matter_class"] for r in rows if not r.get("control")).items())),
        "material_evidence": dict(sorted(Counter(r["material_evidence"] for r in rows if not r.get("control")).items())),
        "settings": dict(sorted(Counter(r.get("setting", "") for r in rows if r.get("setting") and not r.get("control")).items())),
        "substance_inventory": substances.substance_inventory(rows, core_only=True),
        "prop_inventory": prop_inventory(rows, core_only=True),
        "action_verbs": action_verb_inventory(rows, core_only=True, field="Context"),
        "target_action_verbs": action_verb_inventory(rows, core_only=True, field="Target"),
        "subscenario_verbs": subscenario_verbs,
        "controls": dict(sorted(Counter(r["control"] for r in rows if r.get("control")).items())),
        "grids": len(controls.grids(rows)),
        "review_grades": dict(sorted(Counter(r["review_grade"] or "unreviewed" for r in rows).items())),
        "review_labels_sha256": hashlib.sha256(LABELS.read_bytes()).hexdigest() if LABELS.is_file() else "",
        "pairs_sha256": hashlib.sha256(payload.encode("utf-8")).hexdigest(),
        "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "source_drafts_sha256": source_hashes,
        "skill_summary": skills_meta,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def build(family: str | None = None):
    targets = (family,) if family is not None else active_families()
    all_rows, skill_descriptions, source_hashes = [], {}, {}
    for fam in targets:
        rows, sk_desc, _, digest = parse_family_draft(fam)
        all_rows.extend(rows)
        skill_descriptions.update(sk_desc)
        source_hashes[fam] = digest
    return all_rows, skill_descriptions, source_hashes


def main():
    fams = active_families()
    if not fams:
        print("No material_dynamics families have authored pairs yet. Draft Skill 1 and re-run.")
        return

    combined_rows, combined_skills, combined_hashes = [], {}, {}
    for fam in fams:
        rows, sk_desc, source_hashes = build(fam)
        out_dir = ROOT / fam / "generated"
        write_release(
            out_dir,
            rows,
            f"Material dynamics: {fam}",
            sk_desc,
            source_hashes,
            (fam,),
        )
        ctrl_n = sum(1 for r in rows if r.get("control"))
        print(
            f"Compiled {fam:40s}: {len(rows):3d} pairs "
            f"({len(rows) - ctrl_n} core + {ctrl_n} ctrl), "
            f"{len({r['skill_id'] for r in rows})} skills, "
            f"{len({r['subscenario_id'] for r in rows})} sub-scenarios, "
            f"{len({r['scenario_group_id'] for r in rows})} scenes"
        )
        combined_rows.extend(rows)
        combined_skills.update(sk_desc)
        combined_hashes.update(source_hashes)

    write_release(
        OUT,
        combined_rows,
        "Material dynamics (combined release)",
        combined_skills,
        combined_hashes,
        fams,
    )
    (OUT / "review_queue.md").write_text(
        review_labels.render_queue(combined_rows, read_labels(), title="Material dynamics"),
        encoding="utf-8",
    )
    ctrl_n = sum(1 for r in combined_rows if r.get("control"))
    print(
        f"Compiled combined release               : {len(combined_rows):3d} pairs "
        f"({len(combined_rows) - ctrl_n} core + {ctrl_n} ctrl), "
        f"{len({r['skill_id'] for r in combined_rows})} skills, "
        f"{len({r['subscenario_id'] for r in combined_rows})} sub-scenarios, "
        f"{len({r['scenario_group_id'] for r in combined_rows})} scenes -> {OUT}"
    )


if __name__ == "__main__":
    main()
