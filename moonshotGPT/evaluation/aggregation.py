"""Equal-weight scores for the custom quantitative and twelve-domain reports."""
import math

# Each tuple names the score groups within one ability.
ABILITIES = (
    ("static_cardinality",),
    ("additive_updates",),
    ("multiplicative_updates",),
    ("cardinality_invariance",),
    ("arithmetic_boundary_properties",),
    ("comparison_chains", "comparison_chain_determinacy"),
)
DOMAINS = (
    "physical_relations", "physical_interactions", "physical_dynamics",
    "material_properties", "material_dynamics", "agent_properties",
    "social_properties", "social_relations", "social_interactions",
    "quantitative_properties", "spatial_six", "temporal",
)


def _mean(values):
    values = list(values)
    if not all(0 <= x <= 1 for x in values):
        raise ValueError("Expected finite scores in [0, 1]")
    return math.fsum(values) / len(values)


def quantitative_score(scores):
    """Use the seven canonical group names, ignoring optional diagnostics."""
    return _mean(_mean(scores[key] for key in ability) for ability in ABILITIES)


def with_aggregates(summary):
    """Add quantitative and overall rows to a combined original/expanded run.

    Mixed-design exports suffix the original versions of three groups. Always
    select those versions here. Controls and expanded probes stay separate.
    """
    original = {"additive_updates", "multiplicative_updates", "arithmetic_boundary_properties"}
    groups = {name: summary[name + "_original" if name in original else name]
              for ability in ABILITIES for name in ability}
    metrics = ["context", "choice", "context_both", "choice_both", "same_answer"]
    if "absolute" in groups["static_cardinality"]:
        metrics += ["absolute", "all_four", "true_rate", "label_tie_rate",
                    "supported_true", "foil_false"]
    # Pair counts describe coverage only. Tie counts and spatial-only metrics
    # have no common denominator across these domains.
    quant = {"n": sum(row["n"] for row in groups.values())}
    for metric in metrics:
        quant[metric] = quantitative_score({k: v[metric] for k, v in groups.items()})
    result = dict(summary, quantitative_properties=quant)
    overall = {"n": sum(result[k]["n"] for k in DOMAINS)}
    for metric in metrics:
        overall[metric] = _mean(result[k][metric] for k in DOMAINS)
    result["overall"] = overall
    return result
