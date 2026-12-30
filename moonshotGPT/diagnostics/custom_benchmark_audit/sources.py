"""Select current releases and adapt source keys without using model predictions."""
from collections import Counter, defaultdict
import gzip
import hashlib
from importlib import import_module
from itertools import combinations
import json
from pathlib import Path

from data.quantitative_properties import report as quant

DATA = Path(__file__).resolve().parents[2] / "data"
SUITES = ("quantitative_properties", "spatial", "spatial_everyday_scenes",
          "temporal_relations_pilot")
TEXT = ("Context1", "Context2", "Target1", "Target2")


def checked(path, files):
    manifest = json.loads((path.parent / "manifest.json").read_bytes())
    if path.name == "neutral_probes.jsonl" and not path.exists():
        with gzip.open(path.with_suffix(".jsonl.gz"), "rb") as stream:
            blob = stream.read()
    else:
        blob = path.read_bytes()
    digest = hashlib.sha256(blob).hexdigest()
    if path.name == "neutral_probes.jsonl":
        expected = manifest["neutral_probes_sha256"]
    else:
        expected = (manifest.get("file_sha256") or manifest["hashes"])[path.name]
    if digest != expected:
        raise ValueError(f"Mismatch with manifest for {path}")
    files[str(path.relative_to(DATA))] = dict(version=manifest["version"], sha256=digest)
    return blob


def adapt(r, category, scene, family, skill, topic, template, pid):
    # Retain both source texts and the actual orientation. Scoring reorders
    # the matrix only after all text features have been computed.
    key = tuple(r["correct_target_for_context" + i] for i in "12")
    if set(key) != {"Target1", "Target2"}:
        raise ValueError(f"Expected complementary binary answers for {pid}: {key}")
    if not all(r[k].strip() for k in TEXT) or r["Target1"] == r["Target2"] or r["Context1"] == r["Context2"]:
        raise ValueError(f"Invalid contrast in {pid}")
    return dict(category=category, family=family, skill_id=skill, scenario_group_id=scene,
                topic=topic, target_template_id=template, pair_id=pid, key1=key[0], key2=key[1],
                **{k: r[k] for k in TEXT})


def quantitative(files):
    for name, module in quant.DATASETS.items():
        src = import_module("data.quantitative_properties." + module)
        file = src.BLOCK_FILES[quant.CHAIN_BLOCKS[name]] if name in quant.CHAIN_BLOCKS else "pairs.jsonl"
        rows, weights, raw = quant.load_dataset(name)
        if raw != checked(Path(src.OUT) / file, files):
            raise ValueError(f"Stale {name} input")
        sections = [(name, rows, "core" if name in quant.DEFAULT_SUBCATEGORIES else "diagnostic")]
        if name in quant.CONTROL_SUBCATEGORIES:
            baseline = name == "cardinality_invariance"
            suffix = "baseline" if baseline else "final_count"
            controls, _, _ = quant.control_design(name, rows, weights)
            disk = list(map(json.loads, checked(Path(src.OUT) / (suffix + "_pairs.jsonl"), files).splitlines()))
            if {r["pair_id"]: [r[k] for k in TEXT] for r in disk} != {
                    r["pair_id"]: [r[k] for k in TEXT] for r in controls}:
                raise ValueError(f"Control mismatch for {name}")
            sections.append((name + "_" + suffix, controls, "control"))
        for category, records, role in sections:
            batch = []
            for r in records:
                scene = (r.get("scene_cluster_id") or r.get("scene_id") or r.get("family_id")
                         or r.get("basic_design_id") or r.get("setting_id"))
                family = (r.get("branch") or r.get("property_id") or r.get("setting_id")
                          or r.get("operation") or r.get("route_id") or r.get("family_id") or name)
                topic = r.get("setting_id") or (scene if name == "static_cardinality" else "coin inventories")
                batch.append(adapt(r, category, scene, family, r["contrast_id"], topic,
                                   r["target_template_id"], r["pair_id"]))
            yield category, role, batch


def spatial(files):
    # This frozen view contains the selected shortened-v2 texts, both supplements
    # and the original keys. No C0, scores, model paths or hidden states are features.
    blob = checked(DATA / "spatial_relations/supplemental/spatial_neutral_context_probe/generated/neutral_probes.jsonl", files)
    specs = json.loads((DATA / "spatial_relations/qwen3_step19500_shortened_v2.json").read_text())["sources"]
    expected = {s["category"]: s["expected_pairs"] for s in specs}
    batches = defaultdict(list)
    for line in blob.splitlines():
        r = json.loads(line)
        category = r["category"]
        if r["source_dataset"] == "minimal_cardinal":
            category = "minimal_cardinal_" + category
        family = r["family"]
        case = family if category == "closer_farther" else r["case_id"]
        topic = {"above_below": "vertical positions", "left_right": "screen positions",
                 "front_behind": "relative facing", "close_far": case,
                 "closer_farther": "motion and distance"}.get(category, "map locations")
        row = adapt(r, category, case, family, r["evidence"], topic, r["contrast"], r["source_pair_id"])
        row["source_block"] = r["benchmark_block"]
        batches[category].append(row)
    if {k:len(v) for k,v in batches.items() if k in expected} != expected:
        raise ValueError("Spatial selection differs from shortened v2")
    for category in sorted(batches):
        yield category, "core" if category in expected else "supplement", batches[category]


def pilots(suite, files):
    everyday = suite == "spatial_everyday_scenes"
    base = DATA / "spatial_relations/supplemental" if everyday else DATA
    path = base / suite / "generated"
    pairs = checked(path / ("probes.jsonl" if everyday else "pairs.jsonl"), files)
    batch = []
    for r in map(json.loads, pairs.splitlines()):
        if everyday:
            batch.append(adapt(r, suite, r["scene_cluster_id"], r["category"], r["event_family"],
                               r["setting"], r["category"], r["probe_id"]))
        else:
            batch.append(adapt(r, suite, r["scenario_group_id"], r["category"],
                               r["family"], r["category"], r["target1_relation"] + "/" + r["target2_relation"],
                               r["pair_id"]))
    yield suite, "candidate" if everyday else "pilot", batch
    if everyday:
        return
    sets = defaultdict(list)
    for r in map(json.loads, checked(path / "boundary_probes.jsonl", files).splitlines()):
        sets[r["boundary_set_id"]].append(r)
    projections = []
    category = suite + "_boundaries"
    for key, probes in sets.items():
        triplet = sorted(probes, key=lambda r: r["correct_target_index"])
        if [r["correct_target_index"] for r in triplet] != [0,1,2] or any(
                r["targets"] != triplet[0]["targets"] or len(r["targets"]) != 3 for r in triplet):
            raise ValueError(f"Unexpected boundary design {key}")
        for i,j in combinations(range(3), 2):
            a,b = triplet[i],triplet[j]
            pair = dict(Context1=a["context"], Context2=b["context"], Target1=a["targets"][i],
                        Target2=b["targets"][j], correct_target_for_context1="Target1",
                        correct_target_for_context2="Target2")
            projections.append(adapt(pair, category, a["scenario_group_id"], a["category"],
                                     "boundary", a["category"],
                                     a["correct_relation"] + "/" + b["correct_relation"], f"{key}__{i}_{j}"))
    yield category, "pairwise boundary diagnostic", projections


def load(suites=SUITES):
    files, data, metadata = {}, {}, {}
    for suite in suites:
        if suite not in SUITES:
            raise ValueError(f"Unknown audit suite {suite!r}")
        batches = (quantitative(files) if suite == "quantitative_properties" else
                   spatial(files) if suite == "spatial" else pilots(suite, files))
        for category, role, rows in batches:
            if not rows or category in data or len({r["pair_id"] for r in rows}) != len(rows):
                raise ValueError(f"Empty or duplicate IDs in {category}")
            if not all(r["scenario_group_id"] for r in rows):
                raise ValueError(f"Missing scene ID in {category}")
            data[category] = rows
            metadata[category] = dict(suite=suite, role=role, pairs=len(rows),
                                      scenes=len({r["scenario_group_id"] for r in rows}),
                                      reversed_keys=sum(r["key1"] == "Target2" for r in rows))
    return data, metadata, files
