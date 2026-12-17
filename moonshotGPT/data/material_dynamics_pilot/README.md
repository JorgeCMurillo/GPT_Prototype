# Custom material dynamics (`material_dynamics_v0_1`)

Minimal-pair benchmark testing how everyday materials dynamically flow, mix, separate, conduct heat, cure, age, and burn over time across solids, granular matter, liquids, and gases. Official EWoK items were not consulted.

## Planned families

| Family | Status | Focus |
| --- | --- | --- |
| [`flow_pouring_and_clogging`](flow_pouring_and_clogging/flow_pouring_and_clogging_v0_1_draft.md) | Planned (0 pairs) | Liquid viscosity, pouring/dripping/spreading speed, temperature thinning, granular pouring vs. jamming/clumping, flow dissociations |
| [`mixing_dissolving_and_settling`](mixing_dissolving_and_settling/mixing_dissolving_and_settling_v0_1_draft.md) | Planned (0 pairs) | Water solubility vs. insoluble grains, stirring/temperature/grain-size dissolution rates, miscibility & suspension settling, mixing dissociations |
| [`thermal_conduction_and_heat_response`](thermal_conduction_and_heat_response/thermal_conduction_and_heat_response_v0_1_draft.md) | Planned (0 pairs) | Material thermal conduction along handles/surfaces, room-temp cold-feel & contact melting, material-specific softening/melting vs. heat-resistant solids, thermal dissociations |
| [`drying_curing_and_environmental_aging`](drying_curing_and_environmental_aging/drying_curing_and_environmental_aging_v0_1_draft.md) | Planned (0 pairs) | Air drying/curing & hardening, iron/steel rusting vs. corrosion-resistant materials, humidity caking, wood warping & hydration swelling, aging dissociations |
| [`combustion_charring_and_fire_resistance`](combustion_charring_and_fire_resistance/combustion_charring_and_fire_resistance_v0_1_draft.md) | Planned (0 pairs) | Flammable vs. fireproof solids, combustible vs. nonflammable liquids & gases, oxygen supply/smothering & moisture inhibition, combustion dissociations |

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
- **Controlled substance catalog:** Imports [substances.py](../material_properties_pilot/substances.py) (111 everyday substances across 14 balanced subcategories), tracked in `manifest.json` alongside `matter_class`, `material_evidence`, `setting`, `prop_inventory`, `action_verbs`, `target_action_verbs`, and `subscenario_verbs`.
- **Weighting & scoring:** Uses the 7-level uniform-tree hierarchy:
  `category -> family -> skill_id -> subscenario_id -> scenario_group_id -> contrast_design_id -> pair_id`.
  Both `ewok_context_sensitivity` (default) and `completion_choice` are supported via `data.material_dynamics_pilot.report`.

## Compile & test

Run from the repository root:

```bash
~/miniconda3/envs/babylm/bin/python data/material_dynamics_pilot/generate.py
~/miniconda3/envs/babylm/bin/python -m pytest -q data/material_dynamics_pilot/test_generate_and_report.py
```
