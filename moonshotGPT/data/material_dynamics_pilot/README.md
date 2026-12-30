# Material dynamics

The default evaluation includes [counterbalanced mention orders](order_controls.csv) via the [shared loader](../../evaluation/mention_order/) and contains **808 pairs**. The source release and its review records are documented below.

**806 pairs across five families** · 536 core pairs and 270 matched controls

[Read all examples](generated/review.md) · [Pairs and answer keys (JSONL)](generated/pairs.jsonl) · [Release manifest](generated/manifest.json)

These pairs test how everyday materials flow, mix, separate, conduct heat, cure, age and burn. The authors developed the examples independently of the official EWoK items.

## Families

| Family | Pairs | Focus |
| --- | --- | --- |
| [Flow, pouring and clogging](flow_pouring_and_clogging/flow_pouring_and_clogging_v0_1_draft.md) · [Examples](flow_pouring_and_clogging/generated/review.md) | **158** (104 core + 54 controls) · 2 grids `FP13`, `FP16` | Liquid viscosity, pouring/dripping/spreading speed, temperature thinning, granular pouring vs. jamming/clumping, flow dissociations |
| [Mixing, dissolving and settling](mixing_dissolving_and_settling/mixing_dissolving_and_settling_v0_1_draft.md) · [Examples](mixing_dissolving_and_settling/generated/review.md) | **150** (96 core + 54 controls) · 2 grids `MS13`, `MS16` | Water solubility vs. insoluble grains, stirring/temperature/grain-size dissolution rates, miscibility & suspension settling, mixing dissociations |
| [Thermal conduction and heat response](thermal_conduction_and_heat_response/thermal_conduction_and_heat_response_v0_1_draft.md) · [Examples](thermal_conduction_and_heat_response/generated/review.md) | **150** (96 core + 54 controls) · 2 grids `TC13`, `TC16` | Material thermal conduction along handles/surfaces, room-temp cold-feel & contact melting, material-specific softening/melting vs. heat-resistant solids, thermal dissociations |
| [Drying, curing and environmental aging](drying_curing_and_environmental_aging/drying_curing_and_environmental_aging_v0_1_draft.md) · [Examples](drying_curing_and_environmental_aging/generated/review.md) | **166** (112 core + 54 controls) · 2 grids `DC13`, `DC16` | Air drying/curing & hardening, iron/steel rusting vs. corrosion-resistant materials, humidity caking, wood warping & UV aging, aging dissociations |
| [Combustion, charring and fire resistance](combustion_charring_and_fire_resistance/combustion_charring_and_fire_resistance_v0_1_draft.md) · [Examples](combustion_charring_and_fire_resistance/generated/review.md) | **182** (128 core + 54 controls) · 2 grids `CF13`, `CF16` | Flammable vs. fireproof solids, combustible vs. nonflammable liquids & gases, oxygen supply/smothering & moisture inhibition, combustion dissociations |

## Scope exclusions

To keep `material_dynamics` orthogonal to existing custom physics suites, exclude:
- **Static geometry, fit, size, support & coupling** → `physical_relations_pilot`
- **External solid objects dragged/dropped through stationary fluids (`FD06`)** → `physical_dynamics_pilot/fluid_drag_and_lift`
- **Top-vs-bottom density layering (`BD03`) & floating/sinking** → `physical_dynamics_pilot/buoyancy_and_density`
- **Generic heat flow, thermal barriers/lids (`covered` vs. `open`), convection, radiation, generic water/ice phase changes, rubbing heat & volume/capacity** → `physical_interactions_pilot/thermal_interactions`
- **Static shape/volume retention, compressibility, static granular piling vs. liquid leveling, permeability/filtration, immediate wet-paper tearing, surface hardness, and optics** → `material_properties_pilot`

## Minimal-pair constraints

- **Scene minimalism:** Default to **1 material/object + 1 tool/environment** (at most 1 actor, no extra props). Introduce a 2nd entity only when structurally required (`role_swap__variable_swap` or `mention_order` cells in 2×2 grids).
- **Length caps:** Contexts `<= 20` words (`|C1 - C2| <= 2`); targets `<= 12` words (`|T1 - T2| <= 2`).
- **Qualitative only:** Zero digits (`\d`, so write `carbon dioxide` rather than `CO2`); no `"identical"` or cardinal directions (`north`/`south`/`east`/`west`).
- **Controlled substance catalog:** Extends [material_properties_pilot/substances.py](../material_properties_pilot/substances.py) in [substances.py](substances.py) (**177 everyday substances across 23 balanced subcategories**, with `157 / 177` used in v0.1), tracked in `manifest.json` alongside `matter_class`, `material_evidence`, `setting`, `prop_inventory`, `action_verbs`, `target_action_verbs`, and `subscenario_verbs`.
- **Weighting & scoring:** Uses the 7-level uniform-tree hierarchy:
  `category -> family -> skill_id -> subscenario_id -> scenario_group_id -> contrast_design_id -> pair_id`.
  Both `ewok_context_sensitivity` (default) and `completion_choice` are supported via `data.material_dynamics_pilot.report`.

## Regenerate and test

Follow the [setup instructions](../README.md#setup-and-checks), then run these commands from `moonshotGPT/`.

```bash
python data/material_dynamics_pilot/generate.py
python -m pytest -q data/material_dynamics_pilot/test_generate_and_report.py
```
