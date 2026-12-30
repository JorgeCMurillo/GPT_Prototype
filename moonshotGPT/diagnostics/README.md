# Cross-domain diagnostics

The [12 domain scores](../data/) exclude these diagnostics. Run commands from `moonshotGPT/`.

| Directory | Use |
| --- | --- |
| [Equivalent comparisons](target_converse_pilot/) | Exchange the arguments of a comparison and reverse the relation while preserving its meaning. |
| [Neutral contexts](neutral_context_prior_probe/) | Measure answer preferences without decisive context. This is a historical snapshot of 19 releases. |
| [Physical audit](physical_heuristic_audit/) | Test simple rules and learned cues on physical benchmarks. Includes language checks used by the generators. |
| [Other benchmark audits](custom_benchmark_audit/) | Inspect quantitative, spatial and temporal shortcuts and audit the use of habitual language. |

See the [audit commands](../data/README.md#design-audits) and [supplemental spatial probes](../data/spatial_relations/supplemental/). Each domain keeps its own wording controls. The common [mention-order loader](../evaluation/mention_order/) checks their balance.
