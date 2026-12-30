# Benchmark checks

Read-only analysis of `moonshotGPT`. Default refers to the evaluation inputs at the time of the review.

## Source releases and default evaluation inputs

The seven domains with an order expansion use the saved `mention_order_v1_appraisal_v2` export. The script verifies the input hashes and recomputes the saved weights. Source counts come from its manifest. Social Properties and Social Interactions use their local loaders. Social Properties already includes its own reversals.

| Domain | Source | Default | Scoring scenes | Linked groups | Grids spanning scenes | Tagged grids | Cluster IDs differing from scene IDs |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Physical relations | 578 | 609 | 200 | 200 | 0 | 0 | 0 |
| Physical interactions | 719 | 761 | 367 | 352 | 13 | 20 | 0 |
| Physical dynamics | 1096 | 1223 | 661 | 641 | 22 | 22 | 0 |
| Material properties | 646 | 653 | 376 | 366 | 10 | 10 | 0 |
| Material dynamics | 806 | 808 | 536 | 526 | 10 | 10 | 0 |
| Agent properties | 1054 | 1182 | 706 | 594 | 12 | 12 | 0 |
| Social properties | 647 | 647 | 384 | 351 | 8 | 8 | 0 |
| Social relations | 1162 | 1587 | 720 | 633 | 14 | 14 | 0 |
| Social interactions | 481 | 481 | 304 | 215 | 9 | 9 | 0 |

The 7,951 default items contain 76 distinct pair IDs reused across domains. The order expansion adds 762 items. Both the raw and weighted first-mention checks pass within 1,221 eligible scenes.

Scoring scenes use category, family and scenario group within a domain. Linked groups join these scenes transitively by exact shared context, tagged grid and parent, order, source, match or cross-direction links. They are candidate groups for splits. They can still share templates or topics. This calculation excludes undocumented links, matches across domains and grids defined only in prose.

## Authoring and direction links

| Domain | Complete five-field entries | Default items marked needs_new_review | Regularity IDs | IDs with both directions | Distinct linked pairs of items | Links across scenes |
| --- | --- | --- | --- | --- | --- | --- |
| Agent properties | 107/107 | 1182 | 349 | 113 | 100 | 100 |
| Social properties | 48/48 | 647 | 350 | 25 | 25 | 25 |
| Social relations | 86/86 | 1587 | 634 | 72 | 72 | 72 |
| Social interactions | 38/38 | 481 | 215 | 80 | 80 | 80 |

The working manifests cover exactly the sub-scenario IDs in these evaluation inputs. The fields are `plain_goal`, `explicit_conditions`, `required_background`, `strongest_alternative`, `expected_invariant`. A populated field measures documentation coverage. The review column describes the exported status only.

These explicit direction links have no reciprocal pointer. Decide whether they denote a shared principle or a matched episode before using them as within-episode comparisons.

| Domain | From | To |
| --- | --- | --- |
| Agent properties | KB12c | KB09f |
| Agent properties | KB12e | KB10b |
| Agent properties | KB12i | KB09i |

## First-mention rule on eligible rows

The rule uses the first differing target label when both labels occur in each context of an eligible variable swap. Weights are recomputed for each selection, then normalized over eligible items. Uneven scenes have unequal weighted scores for first and second mention.

| Selection | Items | Raw hits / eligible choices | Weighted accuracy | Uneven / eligible scenes |
| --- | --- | --- | --- | --- |
| Physical Dynamics, source | 1096 | 422/846 | 49.952% | 120/260 |
| Physical Dynamics, default | 1223 | 550/1100 | 50.000% | 0/260 |
| Social Properties, drop all controls | 384 | 125/126 | 99.206% | 62/63 |
| Social Properties, balanced_core | 455 | 126/252 | 50.000% | 0/63 |
| Social Properties, full | 647 | 164/328 | 50.000% | 0/63 |

## Other scoring designs

Each quantitative ability has equal weight. An individual context can recur within and across score groups.

| Quantitative score groups per ability | Original items | Distinct context texts within ability |
| --- | --- | --- |
| static_cardinality | 992 | 172 |
| additive_updates | 120 | 18 |
| multiplicative_updates | 80 | 24 |
| cardinality_invariance | 160 | 48 |
| arithmetic_boundary_properties | 124 | 42 |
| comparison_chains + comparison_chain_determinacy | 114 | 54 |

Temporal Relations records 30 binary items and 3 separate three-way boundary sets.

The shortened spatial v2 selection expects 16,380 items. Here are the saved family-balanced above/below rule checks using cutoff 4, with the cutoff-3 sensitivity check in the last column.

| Selection | Sole mover or answer subject | Both correct | Compare both levels | Mover or subject at 3 |
| --- | --- | --- | --- | --- |
| original | 100.00% | 100.00% | 100.00% | 93.33% |
| fixed_target | 62.50% | 25.00% | 100.00% | 62.50% |
| same_band | 50.00% | 0.00% | 100.00% | 80.83% |

## Neutral-context snapshot

The saved neutral_c0_v0_1 payload matches its own manifest. 2 of its 19 sources differ from the working tree. This check uses the source files at analysis time, before any order expansion. Those files can be newer than the frozen export. Changes are counted over four texts and two keys at common IDs.

| Source | Snapshot | Working | Added IDs | Removed IDs | Changed at same ID | Working SHA-256 |
| --- | --- | --- | --- | --- | --- | --- |
| agent_properties | 1054 | 1054 | 0 | 0 | 117 | 3f25fc1f487f370a00a4c4399ccb827546c59a56579659a0830853711a667372 |
| social_properties | 592 | 647 | 55 | 0 | 0 | 408ec3c1b51ae7703b34c489f9552414f6f0847abcec26bcb7615e1b687aba96 |

The registry omits social_interactions.

## Social Interactions

| Family | Substantive skills | Cue-block items | All items | Cue share within family | Cue share of domain |
| --- | --- | --- | --- | --- | --- |
| helping_and_hindering | 3 | 26 | 127 | 25.00% | 6.25% |
| requests_and_responses | 2 | 27 | 102 | 33.33% | 8.33% |
| agreement_and_disagreement | 2 | 26 | 102 | 33.33% | 8.33% |
| threats_and_incentives | 3 | 39 | 150 | 25.00% | 6.25% |

Together the four cue blocks contain 118 items with 29.17% of the full score. They include the grids and other contrasts.

Recomputed with the release reporter from `llama31_8b_qwen25_7b_20261225_2315` mean target-token scores after matching all four texts, keys and weights. Each axis has two decisions per item. The substantive column uses the reporter’s reweighted subset excluding the four cue blocks. Other controls remain.

| Model | Axis | Full | Both judgments correct | Substantive only | Perfect grids |
| --- | --- | --- | --- | --- | --- |
| Llama 3.1 8B Instruct | ewok_context_sensitivity | 70.60% | 47.15% | 72.29% | 1/9 |
| Llama 3.1 8B Instruct | completion_choice | 59.59% | 23.03% | 61.39% | 1/9 |
| Qwen2.5 7B base | ewok_context_sensitivity | 66.35% | 40.15% | 67.60% | 1/9 |
| Qwen2.5 7B base | completion_choice | 58.03% | 19.05% | 58.94% | 0/9 |

Completion choices below preserve the stored candidate order. A perfect grid requires all eight judgments on that axis.

| Model | Item | Choice under C1 | Choice under C2 | Key C1 | Key C2 |
| --- | --- | --- | --- | --- | --- |
| Llama 3.1 8B Instruct | HH09a | T1 | T2 | Target1 | Target2 |
| Llama 3.1 8B Instruct | HH09b | T2 | T1 | Target1 | Target2 |
| Llama 3.1 8B Instruct | HH09c | T1 | T2 | Target1 | Target2 |
| Llama 3.1 8B Instruct | HH09d | T2 | T1 | Target1 | Target2 |
| Llama 3.1 8B Instruct | RR07a | T2 | T2 | Target1 | Target2 |
| Llama 3.1 8B Instruct | RR07b | T2 | T2 | Target1 | Target2 |
| Llama 3.1 8B Instruct | RR07c | T2 | T2 | Target1 | Target2 |
| Llama 3.1 8B Instruct | RR07d | T2 | T2 | Target1 | Target2 |
| Qwen2.5 7B base | HH09a | T2 | T2 | Target1 | Target2 |
| Qwen2.5 7B base | HH09b | T2 | T2 | Target1 | Target2 |
| Qwen2.5 7B base | HH09c | T2 | T2 | Target1 | Target2 |
| Qwen2.5 7B base | HH09d | T2 | T2 | Target1 | Target2 |
| Qwen2.5 7B base | RR07a | T2 | T2 | Target1 | Target2 |
| Qwen2.5 7B base | RR07b | T2 | T2 | Target1 | Target2 |
| Qwen2.5 7B base | RR07c | T2 | T2 | Target1 | Target2 |
| Qwen2.5 7B base | RR07d | T2 | T2 | Target1 | Target2 |

## Pilot input hashes

SHA-256 of the source and evaluation JSONL bytes. The seven expanded source hashes come from the export manifest. Physical Relations combines three releases.

| Domain | Source | Default |
| --- | --- | --- |
| physical_relations | c8c9768574ec1c58a606f652c81c182ff24ef565029b12d79461f42c9b648001 | a90f194eb9cc89891851cb80396540512d7de58751f5d5c9043f7fd9bce19838 |
| physical_interactions | 54d3466264602571a709b5889bc8aad4d07aa1191678d5b38f398552b41dfeb7 | 04ce12a518af982a9c6aca8591549e31b9ba0e158b0ead1f0fdb792c081f4e96 |
| physical_dynamics | ecc6cf198cd471bed6f5ce817a3fa967005d46451fc2841857705133d1d8c5d6 | 67d6ba07db5470d610d02b687e62215389f66b3955588d8b335d1b4b4c79a485 |
| material_properties | 7380dfb1cd0e920aec21196a1092acb9f9a2125d6824393c15322d720337eb5f | 70ed487f8d4c5f70630b861ec8842509c3726a292bf6ed34b20f6649a8c618b1 |
| material_dynamics | 4deaca9e35756e5bcf007929a0b83b7963a88ca19cc4b6330923704636a094fb | f2a7d39265cdd8827e94b94153c56506850dc292c9718cb29ab5a7cf51b06739 |
| agent_properties | 9430b97407e831416e0c97d58252221b9f023776b2e1b94c7a6885204c4f2340 | 24fb3a6600387d6500f48b333864b41a8dca0cbbf9c89c052b50ef0de4541f3b |
| social_properties | 408ec3c1b51ae7703b34c489f9552414f6f0847abcec26bcb7615e1b687aba96 | 408ec3c1b51ae7703b34c489f9552414f6f0847abcec26bcb7615e1b687aba96 |
| social_relations | 74e69915cdf036898e63f828e5b24122fa1051521def3ae818286a7e77ca5ed4 | 36d14ca73d11380dbe349c123040829c76b06c2b6fe89fc412d42a86df4845a4 |
| social_interactions | c09d93530ba9a46c8f131961ea4bd2fa76c88af00efc747d559e3de2f7bad1b3 | c09d93530ba9a46c8f131961ea4bd2fa76c88af00efc747d559e3de2f7bad1b3 |
