# Custom material properties (`material_properties_v0_1`)

The default evaluation includes [counterbalanced mention orders](order_controls.csv) via the [shared loader](../../evaluation/mention_order/) and contains **653 pairs**. The source release and its review records are documented below.

Minimal-pair benchmark testing constitutive material properties across solids, granular matter, liquids, gases, and airborne aerosols. Official EWoK material-properties items were not consulted.

## Planned families

| Family | Status | Focus |
| --- | --- | --- |
| [`states_of_matter_and_compressibility`](states_of_matter_and_compressibility/states_of_matter_and_compressibility_v0_1_draft.md) | Drafted (147 pairs: 80 core + 67 ctrl; 2 grids) | Shape & volume retention, bulk compressibility, trapped gas occupying space, granular piling vs. liquid leveling, state dissociations |
| [`permeability_filtration_and_containment`](permeability_filtration_and_containment/permeability_filtration_and_containment_v0_1_draft.md) | Drafted (118 pairs: 64 core + 54 ctrl; 2 grids) | Waterproof vs. porous/absorbent, mesh/sieve filtration, airtight vs. breathable gas barriers, permeability dissociations |
| [`deformability_and_fracture`](deformability_and_fracture/deformability_and_fracture_v0_1_draft.md) | Drafted (118 pairs: 64 core + 54 ctrl; 2 grids) | Rigid vs. flexible/molding, brittle vs. tough impact, tear resistance & wet weakening, deformability dissociations *(excluding elastic rebound)* |
| [`hardness_and_surface_resistance`](hardness_and_surface_resistance/hardness_and_surface_resistance_v0_1_draft.md) | Drafted (113 pairs: 72 core + 41 ctrl; 2 grids) | Antisymmetric scratch hardness & abrasive wear, blade cutting/puncture/indentation resistance, hardness dissociations |
| [`optical_properties`](optical_properties/optical_properties_v0_1_draft.md) | Drafted (150 pairs: 96 core + 54 ctrl; 2 grids) | Solid transparency/translucency/opacity, liquid/gas/aerosol visibility, reflection/glare/matte finish, optical dissociations |

## Scope exclusions

To keep `material_properties` orthogonal to existing custom physics suites, exclude:
- **Elastic recovery / snap-back / bouncing** → `physical_dynamics_pilot/elasticity_and_restoring_motion`
- **Density, sinking/floating, helium buoyancy** → `physical_dynamics_pilot/buoyancy_and_density`
- **Fluid drag & wind push** → `physical_dynamics_pilot/fluid_drag_and_lift`
- **Thermal conduction, insulation, and melt/freeze/boil phase changes** → `physical_interactions_pilot/thermal_interactions`
- **Surface roughness, slickness, and friction grip** → `physical_interactions_pilot/friction`
- **Magnetism and static charge** → `physical_interactions_pilot/attraction_and_repulsion`
- **Bare solid impenetrability** → `physical_interactions_pilot/collisions_and_reciprocity` (`solidity_and_passage`)

## Minimal-pair constraints

- **Scene minimalism:** Default to **1 object/substance + 1 environment** (at most 1 actor, no extra props). Introduce a 2nd entity only when structurally required (`role_swap__variable_swap`, two-body scratch tests, or `mention_order` cells in 2×2 grids).
- **Length caps:** Contexts `<= 20` words (`|C1 - C2| <= 2`); targets `<= 12` words (`|T1 - T2| <= 2`).
- **Qualitative only:** Zero digits (`\d`, so write `carbon dioxide` rather than `CO2`); no `"identical"` or cardinal directions (`north`/`south`/`east`/`west`).
- **Controlled substance catalog:** [substances.py](substances.py) locks 111 everyday substances across 14 balanced subcategories (`>= 7` per subcategory), tracked in `manifest.json` alongside `matter_class` and `material_evidence` (`named_substance` vs. `anonymous_substance`).
- **Weighting & scoring:** Uses the same 7-level uniform-tree hierarchy as `physical_dynamics_pilot`:
  `category -> family -> skill_id -> subscenario_id -> scenario_group_id -> contrast_design_id -> pair_id`.
  Both `ewok_context_sensitivity` (default) and `completion_choice` are supported via `data.material_properties_pilot.report`.

## Compile & test

Run from the repository root:

```bash
~/miniconda3/envs/babylm/bin/python data/material_properties_pilot/generate.py
~/miniconda3/envs/babylm/bin/python -m pytest -q data/material_properties_pilot/test_generate_and_report.py
```
