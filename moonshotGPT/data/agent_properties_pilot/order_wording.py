"""Wording shared between Agent Properties items and their order controls."""

# Keep different expressions in the matched synonym controls EA08b/j,
# EA10d/k and EA12e/k. Both mention orders use the same wording.
_RELIEF_PHRASES = {
    "EA08j": "finally relaxed",
    "EA09b": "felt relieved", "EA09j": "felt relieved", "EA09g": "felt reassured",
    "EA10b": "felt relieved", "EA10j": "felt relieved", "EA10d": "finally relaxed",
    "EA12e": "felt reassured",
}


def apply_direct_relief(rows):
    for row in rows:
        pid = row.get("order_source_id", row["pair_id"])
        if pid not in _RELIEF_PHRASES:
            continue
        for key in ("Context1", "Context2", "Target1", "Target2"):
            text = row[key]
            text = text.replace("breathed easier", _RELIEF_PHRASES[pid])
            row[key] = text
            row[key.lower() + "_words"] = len(text.split())
        row.update(wording_revision="relief_v4", review_status="needs_new_review",
                   review_note="Check the expression of relief in both contexts and answers.")
