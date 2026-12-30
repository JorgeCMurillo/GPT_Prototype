"""Read the local benchmark loaders and print a Markdown evidence appendix.

Run with Python 3.11 and the benchmark dependencies. No generators are run.
Optional first argument is the path to the custom checkout's moonshotGPT folder.
"""
from collections import Counter, defaultdict
from hashlib import sha256
from importlib import import_module
from pathlib import Path
import csv
import gzip
import json
import math
import sys

sys.dont_write_bytecode = True
ROOT = (Path(sys.argv[1]) if sys.argv[1:] else Path(__file__).resolve().parents[2] / "moonshotGPT").resolve()
if not (ROOT / "runs/research/mention_order_v1_appraisal_v2/manifest.json").is_file():
    raise SystemExit("This historical check needs the December 27 research export. See README.md under Scope and reproduction, or read evidence.md.")
sys.path.insert(0, str(ROOT))
from evaluation.mention_order import first_mention, scene, verify
from data.quantitative_properties import report as quantitative
from evaluation.aggregation import ABILITIES

DATA = ROOT / "data"
EXPORT = ROOT / "runs/research/mention_order_v1_appraisal_v2"
FROZEN = json.loads((EXPORT / "manifest.json").read_bytes())
PILOTS = ("physical_relations", "physical_interactions", "physical_dynamics",
          "material_properties", "material_dynamics", "agent_properties",
          "social_properties", "social_relations", "social_interactions")
DOC = ("plain_goal", "explicit_conditions", "required_background",
       "strongest_alternative", "expected_invariant")


def table(header, rows):
    print()
    print("| " + " | ".join(header) + " |")
    print("|" + " --- |" * len(header))
    for row in rows:
        print("| " + " | ".join(map(str, row)) + " |")
    print()


def components(rows):
    """One candidate grouping per domain. Do not equate this with independence."""
    group = {r["pair_id"]: r["pair_id"] for r in rows}

    def root(pid):
        while group[pid] != pid:
            group[pid] = group[group[pid]]
            pid = group[pid]
        return pid

    seen = {}
    for r in rows:
        pid = r["pair_id"]
        tags = [("scene", scene(r)), ("text", r["Context1"]), ("text", r["Context2"])]
        if r.get("grid"):
            tags.append(("grid", r["family"], r["grid"]))
        links = [r.get(k) for k in ("parent_pair_id", "order_source_id", "matched_pair_id",
                                    "source_pair_id", "cross_direction_pair_id")]
        links.extend(r.get("matched_pair_ids", []))
        links.extend(x.strip() for x in r.get("matched", "").split(","))
        links.extend(seen.setdefault(tag, pid) for tag in tags)
        for other in filter(None, links):
            group[root(pid)] = root(other)
    return len({root(pid) for pid in group})


def mention_check(rows, weights):
    by_scene = defaultdict(list)
    for r in rows:
        hits = first_mention(r)
        if hits is not None:
            by_scene[scene(r)].append((sum(hits), weights[r["pair_id"]]))
    vals = [v for group in by_scene.values() for v in group]
    score = math.fsum(n*w for n, w in vals) / (2*math.fsum(w for n, w in vals))
    uneven = sum(abs(math.fsum((n-1)*w for n, w in v)) > 1e-12 for v in by_scene.values())
    return (len(rows), f"{sum(n for n, w in vals)}/{2*len(vals)}",
            f"{score:.3%}", f"{uneven}/{len(by_scene)}")


def inventory():
    totals, details, comparisons, links, versions = [], [], [], [], []
    ids = Counter()
    added = balanced = 0
    for name in PILOTS:
        mod = import_module(f"data.{name}_pilot.report")
        if name in FROZEN:
            spec = FROZEN[name]
            payload = (EXPORT / f"{name}.jsonl").read_bytes()
            assert sha256(payload).hexdigest() == spec["sha256"]
            rows = list(map(json.loads, payload.splitlines()))
            weights = json.loads((EXPORT / f"{name}.weights.json").read_bytes())
            assert weights == mod.hierarchical_weights(rows)
            source_count, source_hash = spec["original"], spec["source_sha256"]
            assert len(rows) == spec["pairs"] and source_count == sum("order_source_id" not in r for r in rows)
        else:
            rows, weights, payload = mod.load_dataset("all")
            source_count, source_hash = len(rows), sha256(payload).hexdigest()
        index = {r["pair_id"]: r for r in rows}
        assert len(index) == len(rows) and set(index) == set(weights)
        assert all(w > 0 for w in weights.values()) and math.isclose(math.fsum(weights.values()), 1)
        ids.update(index.keys())
        versions.append((name, source_hash, sha256(payload).hexdigest()))
        label = name.replace("_", " ").capitalize()
        if name in FROZEN:
            balanced += verify(rows, weights)
            added += len(rows) - source_count
        groups = {scene(r) for r in rows}
        grids = defaultdict(set)
        for r in rows:
            if r.get("grid"):
                grids[r["family"], r["grid"]].add(scene(r))
        totals.append((label, source_count, len(rows), len(groups), components(rows),
                       sum(len(v) > 1 for v in grids.values()), len(grids),
                       sum(r["scene_cluster_id"] != r["scenario_group_id"] for r in rows)))
        if name == "physical_dynamics":
            src = mod.load_dataset("all", balanced=False)
            assert sha256(src[2]).hexdigest() == source_hash
            comparisons.append(("Physical Dynamics, source", *mention_check(*src[:2])))
            comparisons.append(("Physical Dynamics, default", *mention_check(rows, weights)))
        if name == "social_properties":
            for tag, subset in [("drop all controls", [r for r in rows if not r.get("control")]),
                                ("balanced_core", mod.balanced_core(rows)), ("full", rows)]:
                comparisons.append(("Social Properties, " + tag, *mention_check(subset, mod.hierarchical_weights(subset))))
        if name.startswith(("agent_", "social_")):
            manifest = json.loads((DATA / f"{name}_pilot/generated/manifest.json").read_text())
            meta = manifest["subscenario_metadata"]
            assert set(meta) == {r["subscenario_id"] for r in rows}
            full = sum(all(meta.get(s, {}).get(k) for k in DOC) for s in {r["subscenario_id"] for r in rows})
            directions = defaultdict(set)
            edges = set()
            for r in rows:
                directions[r["regularity_id"]].add(r["inference_direction"])
                if other := r.get("cross_direction_pair_id"):
                    edges.add(tuple(sorted((r["pair_id"], other))))
                    if index[other].get("cross_direction_pair_id") != r["pair_id"]:
                        links.append((label, r["pair_id"], other))
            details.append((label, f"{full}/{manifest['subscenarios']}",
                            sum(r.get("review_status") == "needs_new_review" for r in rows),
                            len(directions), sum(len(d) > 1 for d in directions.values()), len(edges),
                            sum(scene(index[a]) != scene(index[b]) for a, b in edges)))
    print("\n## Source releases and default evaluation inputs")
    print(f"\nThe seven domains with an order expansion use the saved `{EXPORT.name}` export. The script verifies the input hashes and recomputes the saved weights. Source counts come from its manifest. Social Properties and Social Interactions use their local loaders. Social Properties already includes its own reversals.")
    table(["Domain", "Source", "Default", "Scoring scenes", "Linked groups", "Grids spanning scenes", "Tagged grids", "Cluster IDs differing from scene IDs"], totals)
    print(f"The {sum(t[2] for t in totals):,} default items contain {sum(v>1 for v in ids.values())} distinct pair IDs reused across domains. "
          f"The order expansion adds {added} items. Both the raw and weighted first-mention checks pass within {balanced:,} eligible scenes.")
    print("\nScoring scenes use category, family and scenario group within a domain. Linked groups join these scenes transitively by exact shared context, tagged grid and parent, order, source, match or cross-direction links. They are candidate groups for splits. They can still share templates or topics. This calculation excludes undocumented links, matches across domains and grids defined only in prose.")
    print("\n## Authoring and direction links")
    table(["Domain", "Complete five-field entries", "Default items marked needs_new_review", "Regularity IDs", "IDs with both directions", "Distinct linked pairs of items", "Links across scenes"], details)
    print("The working manifests cover exactly the sub-scenario IDs in these evaluation inputs. The fields are " + ", ".join(f"`{k}`" for k in DOC) + ". A populated field measures documentation coverage. The review column describes the exported status only.")
    print("\nThese explicit direction links have no reciprocal pointer. Decide whether they denote a shared principle or a matched episode before using them as within-episode comparisons.")
    table(["Domain", "From", "To"], links)
    print("## First-mention rule on eligible rows")
    print("\nThe rule uses the first differing target label when both labels occur in each context of an eligible variable swap. Weights are recomputed for each selection, then normalized over eligible items. Uneven scenes have unequal weighted scores for first and second mention.")
    table(["Selection", "Items", "Raw hits / eligible choices", "Weighted accuracy", "Uneven / eligible scenes"], comparisons)
    return versions


def other_designs():
    print("## Other scoring designs")
    print("\nEach quantitative ability has equal weight. An individual context can recur within and across score groups.")
    counts = []
    for groups in ABILITIES:
        rows = [r for g in groups for r in quantitative.load_dataset(g)[0]]
        counts.append((" + ".join(groups), len(rows), len({r[k] for r in rows for k in ("Context1", "Context2")})))
    table(["Quantitative score groups per ability", "Original items", "Distinct context texts within ability"], counts)
    time = json.loads((DATA / "temporal_relations_pilot/generated/manifest.json").read_text())
    print(f"Temporal Relations records {time['binary_pairs']} binary items and {time['boundary_sets']} separate three-way boundary sets.")
    spatial = json.loads((DATA / "spatial_relations/qwen3_step19500_shortened_v2.json").read_text())
    print(f"\nThe shortened spatial v2 selection expects {sum(s['expected_pairs'] for s in spatial['sources']):,} items. Here are the saved family-balanced above/below rule checks using cutoff 4, with the cutoff-3 sensitivity check in the last column.")
    scores = json.loads((DATA / "spatial_relations/above_below_situation_probe/counterexamples/generated/shortcut_scores.json").read_text())
    table(["Selection", "Sole mover or answer subject", "Both correct", "Compare both levels", "Mover or subject at 3"],
          [(k, f"{s['sole mover or subject']['accuracy']:.2%}", f"{s['sole mover or subject']['both_correct']:.2%}",
            f"{s['compare both']['accuracy']:.2%}", f"{s['cutoff_sweep']['3']:.2%}") for k, s in scores.items()])


def prior_snapshot():
    folder = ROOT / "diagnostics/neutral_context_prior_probe/generated"
    meta = json.loads((folder / "manifest.json").read_text())
    contents = gzip.decompress((folder / "neutral_probes.jsonl.gz").read_bytes())
    assert sha256(contents).hexdigest() == meta["neutral_probes_sha256"]
    old = defaultdict(dict)
    keys = ("Context1", "Context2", "Target1", "Target2", "correct_target_for_context1", "correct_target_for_context2")
    for row in map(json.loads, contents.splitlines()):
        old[row["suite"]][row["source_pair_id"]] = tuple(row[k] for k in keys)
    changed = []
    for name, spec in meta["sources"].items():
        payload = (DATA / spec["path"]).read_bytes()
        if sha256(payload).hexdigest() != spec["sha256"]:
            current = {r["pair_id"]: tuple(r[k] for k in keys) for r in map(json.loads, payload.splitlines())}
            prev = old[name]
            changed.append((name, len(prev), len(current), len(current.keys()-prev.keys()), len(prev.keys()-current.keys()),
                            sum(current[k] != prev[k] for k in prev.keys() & current.keys()), sha256(payload).hexdigest()))
    print("## Neutral-context snapshot")
    print(f"\nThe saved {meta['version']} payload matches its own manifest. {len(changed)} of its {len(meta['sources'])} sources differ from the working tree. This check uses the source files at analysis time, before any order expansion. Those files can be newer than the frozen export. Changes are counted over four texts and two keys at common IDs.")
    table(["Source", "Snapshot", "Working", "Added IDs", "Removed IDs", "Changed at same ID", "Working SHA-256"], changed)
    absent = sorted(set(PILOTS) - {s["domain"] for s in meta["sources"].values()})
    if absent:
        print("The registry omits " + ", ".join(absent) + ".")


def social_scores():
    from data.social_interactions_pilot import report as mod
    rows, w, _ = mod.load_dataset("all")
    diagnostic = mod.generate.DISSOCIATION_SKILLS
    print("\n## Social Interactions")
    groups = []
    for f in mod.FAMILIES:
        selected = [r for r in rows if r["family"] == f]
        d = [r for r in selected if r["skill_id"] in diagnostic]
        mass = math.fsum(w[r["pair_id"]] for r in d)
        groups.append((f, len({r["skill_id"] for r in selected} - diagnostic), len(d), len(selected),
                       f"{mass/math.fsum(w[r['pair_id']] for r in selected):.2%}", f"{mass:.2%}"))
    table(["Family", "Substantive skills", "Cue-block items", "All items", "Cue share within family", "Cue share of domain"], groups)
    print(f"Together the four cue blocks contain {sum(t[2] for t in groups)} items with "
          f"{math.fsum(w[r['pair_id']] for r in rows if r['skill_id'] in diagnostic):.2%} of the full score. They include the grids and other contrasts.")
    run = ROOT / "runs/research/llama31_8b_qwen25_7b_20261225_2315"
    results, examples = [], []
    for model, label in (("llama", "Llama 3.1 8B Instruct"), ("qwen", "Qwen2.5 7B base")):
        path = run / model / "scores/social_interactions.csv"
        if not path.exists():
            continue
        with path.open(newline="") as stream:
            saved = list(csv.DictReader(stream))
        by_id = {r["id"]: r for r in saved}
        assert set(by_id) == set(w) and len(saved) == len(rows)
        for r in rows:
            old = by_id[r["pair_id"]]
            assert all(old[k] == r[k] for k in ("Context1", "Context2", "Target1", "Target2"))
            assert all(old["gold"+i] == r["correct_target_for_context"+i] for i in "12")
            assert math.isclose(w[r["pair_id"]], float(old["weight"]), abs_tol=1e-12)
        records = [dict(pair_id=r["id"], score_reduction="mean",
                        **{k: float(r[k[:3]]) for k in mod.SCORE_FIELDS}) for r in saved]
        scores = mod.score_both_axes(records, rows, w)
        for axis, (s, _) in scores.items():
            grids = s["control_checks"]["grids"]
            passed = sum(g["all_passed"] for g in grids.values())
            results.append((label, axis, f"{s['accuracy']:.2%}", f"{s['both_directions_correct_rate']:.2%}",
                            f"{s['substantive_skills_only']['accuracy']:.2%}", f"{passed}/{len(grids)}"))
        for grid in ("HH09", "RR07"):
            for suffix in "abcd":
                pid = grid + suffix
                s = by_id[pid]
                def pick(i):
                    a, b = float(s[f"S{i}1"]), float(s[f"S{i}2"])
                    return "T1" if a > b else "T2" if b > a else "tie"
                examples.append((label, pid, pick(1), pick(2), s["gold1"], s["gold2"]))
    if results:
        print(f"\nRecomputed with the release reporter from `{run.name}` mean target-token scores after matching all four texts, keys and weights. Each axis has two decisions per item. The substantive column uses the reporter’s reweighted subset excluding the four cue blocks. Other controls remain.")
        table(["Model", "Axis", "Full", "Both judgments correct", "Substantive only", "Perfect grids"], results)
        print("Completion choices below preserve the stored candidate order. A perfect grid requires all eight judgments on that axis.")
        table(["Model", "Item", "Choice under C1", "Choice under C2", "Key C1", "Key C2"], examples)


if __name__ == "__main__":
    print("# Benchmark checks\n")
    print(f"Read-only analysis of `{ROOT.name}`. Default refers to the evaluation inputs at the time of the review.")
    versions = inventory()
    other_designs()
    prior_snapshot()
    social_scores()
    print("## Pilot input hashes\n")
    print("SHA-256 of the source and evaluation JSONL bytes. The seven expanded source hashes come from the export manifest. Physical Relations combines three releases.")
    table(["Domain", "Source", "Default"], versions)
