# Custom physical dynamics (`physical_dynamics_v0_4`)

The default evaluation includes [counterbalanced mention orders](order_controls.csv) via the [shared loader](../../evaluation/mention_order/) and contains **1,223 pairs**. The source release and its review records are documented below.

These paired scenes test one-step predictions about motion and reverse inferences from observed motion. The original v0.2 release predates the EWoK comparison. That comparison informed the choice of the new rolling cues in v0.3. The v0.1 draft filenames remain stable. Use the version and manifest hashes to distinguish releases.

## Physical principles

The six families use classical mechanics and fluid mechanics to predict motion or infer the conditions that produced it. The examples assume comparable conditions apart from the stated change.

| Family | Principle and example |
| --- | --- |
| Gravity and slopes | **Gravitational acceleration.** A pebble dropped from a high balcony moves faster near the ground than just after release. [GS01a](gravity_and_slopes/gravity_and_slopes_v0_1_draft.md) |
| Kinematics and inertial frames | **Speed, distance and time.** A ferry crossing the same channel at a higher steady speed takes less time. [KI01a](kinematics_and_inertial_frames/kinematics_and_inertial_frames_v0_1_draft.md) |
| Rotation, rolling and pivots | **Torque.** The same perpendicular push turns a gate more easily farther from the hinges because the lever arm is longer. [RP01a](rotation_rolling_and_pivots/rotation_rolling_and_pivots_v0_1_draft.md) |
| Elasticity and restoring motion | **Elastic recovery.** A stretched silicone strip springs back on release. An ordinary strip of soft dough stays stretched. [ER01a](elasticity_and_restoring_motion/elasticity_and_restoring_motion_v0_1_draft.md) |
| Buoyancy and density | **Relative density.** A solid marker floats if it is less dense than water and sinks if it is denser. [BD01a](buoyancy_and_density/buoyancy_and_density_v0_1_draft.md) |
| Fluid drag and lift | **Air resistance.** A bedsheet drifts down more slowly spread flat than rolled into a tight bundle. Its mass stays the same while its exposed area changes. [FD01a](fluid_drag_and_lift/fluid_drag_and_lift_v0_1_draft.md) |

## Fluid drag wording in v0.4

The wording changes cover FD17a/b/g/h and FD20a/b/j/k. Both colors now have the same noun and verb in each comparison. The FD17 contexts say the two blocks drop together. FD20 retains equal speed and the difference in exposed area. The [v0.3 archive](archive/v0_3/pairs.jsonl) and [review history](review_history.csv) preserve the old items and reviews. The eight updated pairs received an editorial check. Their targets, keys and weights are unchanged. Refresh predictions for those eight pairs before comparing releases.

The [shortcut audit](https://github.com/JorgeCMurillo/GPT_Prototype/blob/0eac40bc58ee086b3ec3e8ba86becf6fd2ba6176/moonshotGPT/data/audit_reports/physical_heuristic_audit/dynamics_v0_4/report.md) compares both grids against v0.3 on both scoring axes. The wording was selected using these probes, so the results are diagnostic.

## Rolling and sliding in v0.3

[RP21a–m](rolling_cue_pilot.md) add nine core pairs and four controls under wheel motion. The new sub-scenario receives 1/150 of the combined score. Four equally weighted groups cover direct descriptions, upright orientation, ground contact and visible marks. The full-turn check and three wording controls share their parent designs. A turning wheel can also slip. These items distinguish everyday rolling from sliding without turning.

The 13 pairs received an editorial check with the keys visible. Human grading is pending. The [v0.2 archive](archive/v0_2/pairs.jsonl) preserves all 1,083 original pairs. Only weights within `rolling_geometry_and_wheel_motion` change. Use the same release for comparisons.

## Review the open cases

Start with the [review queue](generated/review_queue.md) or [editable CSV](review_labels.csv). The queue groups open cases by scene. The initial review flagged 23 pairs across 16 scenes.

The first follow-up left 17 pairs across 11 scenes. ER15d, ER15i and BD20f were kept under everyday assumptions. FD17f, GS19d and FD10h received wording changes and a fresh editorial assessment. Their original texts and ratings are in [review history](review_history.csv).

The second follow-up left 13 pairs across 9 scenes. BD19b/e specify thin walls and trapped air, GS05c/f place the barrel on its side across the deck, and GS19d/f specify negligible air resistance. BD20f remains accepted. The history preserves each superseded wording by pair ID and text digest.

The third follow-up left 3 pairs across 2 scenes. GS07c/f specify drum orientation, FD19e gives overall parcel density, ER07c/i fix the bend distance, and ER10f describes sagging strings. BD07a/f identify the rubber’s density without predicting sinking speed. BD14c specifies that the pot would sink if released, and BD19d compares solid and hollow steel balls. These 10 revised pairs received an editorial review. The original ratings remain in the history.

The final three flagged pairs received B after editorial review. BD05d/e specify a drum full of gravel in both mention orders. BD20d compares solid wooden and iron blocks. This clears the initial review queue.

| Grade | Interpretation | Suggested action |
| --- | --- | --- |
| A | The stated conditions strongly support the mapping. | Keep |
| B | The mapping follows under ordinary everyday assumptions. | Keep |
| C | A plausible everyday alternative could change the answer. | Check the wording or initial conditions |
| D | The item is incoherent, incorrect or lacks a defensible mapping. | Repair or exclude after review |

Three agents split the first pass across all 693 pairs. They saw both contexts and two shuffled targets, without the notes or answer key. Each picked the target for the first context and evaluated the opposite mapping for the second. They accepted conventional everyday assumptions and ignored contrived exceptions. Another agent independently checked every C or key disagreement plus GS19f, a related wording control. The second pass covered 24 pairs. These are provisional agent judgments. The labels describe the strength of the mapping independently of the direction of inference.

To record decisions, edit only `human_grade` and `human_note` in [review_labels.csv](review_labels.csv), then recompile. Each row shows both contexts with their keyed outcomes. The first and second grades remain visible. The human grade takes precedence over the second grade, which takes precedence over the first. A human decision closes the queue entry. Grading alone never rewrites a pair, changes its key, or removes it from scoring.

The CSV contains a snapshot of the reviewed text. Make wording changes in the family draft. A changed or new pair enters the queue as unreviewed and receives no previous grade. After a fresh review, update its CSV snapshot and digest using `review_labels.fingerprint(row)`. The release tests check coverage and reject stale reviews.

## Compiled releases

| Family | Skills | Sub-scenarios | Scenes | Pairs (core + controls) | Weight | Comparison grids |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Gravity and slopes](gravity_and_slopes/generated/review.md) | 5 | 20 | 81 | 160 (81 + 79) | 16.67% | 6 |
| [Buoyancy and density](buoyancy_and_density/generated/review.md) | 5 | 20 | 80 | 147 (80 + 67) | 16.67% | 2 |
| [Fluid drag and lift](fluid_drag_and_lift/generated/review.md) | 5 | 20 | 124 | 191 (124 + 67) | 16.67% | 2 |
| [Elasticity and restoring motion](elasticity_and_restoring_motion/generated/review.md) | 5 | 20 | 124 | 195 (124 + 71) | 16.67% | 4 |
| [Rotation, rolling, and pivots](rotation_rolling_and_pivots/generated/review.md) | 5 | 21 | 128 | 208 (133 + 75) | 16.67% | 4 |
| [Kinematics and inertial frames](kinematics_and_inertial_frames/generated/review.md) | 5 | 20 | 124 | 195 (124 + 71) | 16.67% | 4 |
| [Combined](generated/review.md) | **30** | **121** | **661** | **1,096 (666 + 430)** | **100%** | **22** |

All six planned physical-dynamics families are compiled.

## Crossed comparisons

All 390 base controls remain in place, 13 per skill. The 36 additional grid controls share their parent scene's weight. BD12 now distinguishes the density of the whole balloon. FD16c asks about lift at the onset of a drop. FD20 specifies which board exposes less area. ER20 compares the time per swing. RP17–20 cross cue alignment with mention order across leverage distance, wheel size, radial arc speed, and gear size. KI17–20 cross cue alignment with mention order across steady speed vs. size, abrupt braking vs. steady cruise, relative approach direction vs. individual speed, and inherited carrier speed vs. object weight.

The pebble scenes ask which pebble hits faster and which arrives first. Each wording has both mention orders and both color assignments. The higher pebble hits faster and the lower one arrives first.

| Height wording | Higher pebble named first (speed, arrival) | Lower pebble named first (speed, arrival) |
| --- | --- | --- |
| Implicit, balcony and curb | GS20a, GS20b | GS20g, GS20h |
| Explicit absolute, high and low shelves | GS20i, GS20j | GS20k, GS20l |
| Explicit comparative, one pebble starts higher than the other | GS20m, GS20n | GS20o, GS20p |

The other 19 grids cross cue alignment with the position of the correct object. They cover GS17–19, BD17–18, FD17, FD20, ER17–20, RP17–20 and KI17–20. Each grid requires eight correct decisions across four pairs. A tie fails the strict test. Choosing the first object succeeds on exactly four decisions per grid.

## Scoring

Both `ewok_context_sensitivity` (default) and `completion_choice` use the hierarchy below.

`category → family → skill_id → subscenario_id → scenario_group_id → contrast_design_id → pair_id`

Each sub-scenario divides its weight equally across its scene groups. The strict results in `summary["control_checks"]["grids"]` give every cell equal importance and add no points to the overall score. `summary["diagnostic_slices"]` includes height wording, tier, review grade, review status, inference direction and cue alignment. The slices normalize the original weights within each group. The compiled `inference_status` reflects the effective review grade. All flagged items still contribute to the overall score.

## Recompile and test

Run from the repository root.

```bash
python data/physical_dynamics_pilot/generate.py
python -m pytest -q data/physical_dynamics_pilot/test_generate_and_report.py
```
