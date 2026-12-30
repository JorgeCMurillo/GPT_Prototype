"""Check that exchanging arguments preserves the keyed meaning and both variants."""
from collections import Counter
import hashlib
import json
from diagnostics.target_converse_pilot import generate


def test_release():
    rows, hashes = generate.build()
    blob = (generate.OUT/"pairs.jsonl").read_bytes()
    manifest = json.loads((generate.OUT/"manifest.json").read_text())
    assert hashes == manifest["inputs"]
    assert hashlib.sha256(blob).hexdigest() == manifest["pairs_sha256"]
    assert rows == list(map(json.loads,blob.splitlines()))
    assert len(rows) == len({r["pair_id"] for r in rows}) == 30
    assert generate.review(rows) == (generate.OUT/"review.md").read_text()
    for a,b in zip(rows[::2],rows[1::2]):
        assert a["pair_id"] == b["matched_pair_id"]
        assert b["pair_id"] == a["matched_pair_id"]
        for k in ("Context1","Context2","scenario_group_id","category","source_pair_id"):
            assert a[k] == b[k]
        for idx in "12":
            key = f"Target{idx}"
            assert a["correct_target_for_context"+idx] == b["correct_target_for_context"+idx] == key
            assert a[key] != b[key]
            assert Counter(a[key].lower().strip(".").split()) == Counter(b["Target"+("2" if idx=="1" else "1")].lower().strip(".").split())
        assert a["Target1"] != b["Target2"]
