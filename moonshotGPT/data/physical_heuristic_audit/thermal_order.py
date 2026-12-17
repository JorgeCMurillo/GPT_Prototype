"""Compare each original with its saved reversal, generating only for pre-control snapshots."""
import argparse
import csv
from itertools import product
from pathlib import Path
import re

from .rules import base, temperature_order


def reverse_clauses(target):
    match = re.fullmatch(r"(The .+?) (while|and|as) (the .+)\.", target)
    if match:
        left, conjunction, right = match.groups()
        return f"{right.capitalize()} {conjunction} {left.lower()}."


def check(rows):
    rows = list(rows)
    controls = {r["parent"]:r for r in rows if r.get("control") == "target_clause_order"}
    for row in rows:
        if row["subscenario_id"] != "two_body_heat_exchange" or row.get("control") == "target_clause_order":
            continue
        original = [row["Target1"], row["Target2"]]
        reverse = list(map(reverse_clauses, original))
        if not all(reverse):
            continue
        match = controls.get(row["pair_id"])
        if controls:
            if match is None:
                raise ValueError(f"Missing reversal for {row['pair_id']}")
            reverse = [match["Target1"],match["Target2"]]
        if (row["correct_target_for_context1"], row["correct_target_for_context2"]) != ("Target1","Target2"):
            raise ValueError("Expected the draft answer order")
        for condition,targets in (("authored",original),("reordered",reverse)):
            contexts = [row["Context1"],row["Context2"]]
            values = [temperature_order(base.words(c),base.words(t)) for c,t in product(contexts,targets)]
            yield dict(pair_id=row["pair_id"],control_id=match["pair_id"] if match else "",
                       scene=row["scenario_group_id"],condition=condition,
                       Context1=contexts[0],Context2=contexts[1],Target1=targets[0],Target2=targets[1],
                       **{axis:base.decisions(values,axis) for axis in base.AXES})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    folder = parser.parse_args().run
    with (folder/"pairs/thermal_interactions.csv").open() as stream:
        checks = list(check(csv.DictReader(stream)))
    if not checks:
        raise ValueError("No paired thermal clauses found")
    with (folder/"thermal_order.csv").open("x",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=checks[0])
        writer.writeheader()
        writer.writerows(checks)
