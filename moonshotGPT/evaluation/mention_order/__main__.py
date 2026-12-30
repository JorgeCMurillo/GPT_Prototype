"""Export the balanced evaluation snapshots and independently report each family."""
from argparse import ArgumentParser
from collections import Counter
import csv
import hashlib
from importlib import import_module
import json
from pathlib import Path

from . import DOMAINS, RELEASE, first_mention, verify


def measure(rows, weights):
    applicable = [(r, first_mention(r)) for r in rows if first_mention(r) is not None]
    if not applicable:
        return 0, None
    total = sum(weights[r["pair_id"]] for r, _ in applicable)
    correct = sum(weights[r["pair_id"]] * sum(hits) / 2 for r, hits in applicable)
    return len(applicable), round(correct / total, 10)


def export(out):
    out.mkdir(parents=True, exist_ok=True)
    manifest = {}
    summary = []
    review = []
    for domain in DOMAINS:
        report = import_module(f"data.{domain}_pilot.report")
        base, old_weights, source = report.load_base_dataset("all")
        rows, weights, blob = report.load_dataset("all")
        (out / f"{domain}.jsonl").write_bytes(blob)
        (out / f"{domain}.weights.json").write_text(json.dumps(weights, indent=2) + "\n")
        manifest[domain] = dict(
            release=RELEASE, pairs=len(rows), original=len(base),
            additions=dict(Counter(r["order_edit"] for r in rows if "order_edit" in r)),
            balanced_scenes=verify(rows, weights),
            source_sha256=hashlib.sha256(source).hexdigest(),
            sha256=hashlib.sha256(blob).hexdigest(),
        )
        revisions = Counter(r["wording_revision"] for r in rows if "wording_revision" in r)
        if revisions:
            manifest[domain]["wording_revisions"] = dict(revisions)
        sources = {r["pair_id"]: r for r in rows[:len(base)]}
        for row in rows[len(base):]:
            source = sources[row["order_source_id"]]
            review.append(dict(domain=domain, family=row["family"], scene=row["scenario_group_id"],
                               edit=row["order_edit"], source_id=source["pair_id"], pair_id=row["pair_id"],
                               original1=source["Context1"], revised1=row["Context1"],
                               answer1=row[row["correct_target_for_context1"]],
                               original2=source["Context2"], revised2=row["Context2"],
                               answer2=row[row["correct_target_for_context2"]]))
        for family in ["all", *sorted({r["family"] for r in rows})]:
            before = [r for r in base if family == "all" or r["family"] == family]
            after = [r for r in rows if family == "all" or r["family"] == family]
            n, prev = measure(before, old_weights)
            m, now = measure(after, weights)
            summary.append(dict(domain=domain, family=family, before_pairs=len(before), pairs=len(after),
                                eligible_before=n, eligible_after=m, first_before=prev, first_after=now))
            if family == "all":
                print(domain, len(before), len(after), prev, now)
    review.sort(key=lambda r: (r["edit"] != "rephrased", r["domain"], r["family"], r["pair_id"]))
    for filename, records in (("families.csv", summary), ("review.csv", review)):
        with (out / filename).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    export(parser.parse_args().output)
