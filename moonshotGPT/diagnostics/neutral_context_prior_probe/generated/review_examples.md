# Cross-suite neutral-context (`C0`) prior probe examples (`neutral_c0_v0_1`)

Total pairs covered: **8,303** across **19** non-spatial benchmark releases.
Every row sets `correct_target_for_context0: null` and pairs `Context0` with alphabetically canonicalized `(T1, T2)`.

## Rule counts by suite

| Suite | `shared_setup_sentence` | `generic_neutral_frame` | Total |
|---|---:|---:|---:|
| `physical_relations_fit` | 52 | 92 | 144 |
| `physical_relations_size` | 55 | 126 | 181 |
| `physical_relations_support` | 52 | 201 | 253 |
| `physical_interactions` | 148 | 571 | 719 |
| `physical_dynamics` | 362 | 734 | 1096 |
| `material_properties` | 0 | 646 | 646 |
| `material_dynamics` | 0 | 806 | 806 |
| `agent_properties` | 69 | 985 | 1054 |
| `social_properties` | 65 | 527 | 592 |
| `social_relations` | 44 | 1118 | 1162 |
| `quantitative_static_cardinality` | 462 | 530 | 992 |
| `quantitative_additive_updates` | 0 | 120 | 120 |
| `quantitative_multiplicative_updates` | 0 | 80 | 80 |
| `quantitative_cardinality_invariance` | 0 | 160 | 160 |
| `quantitative_arithmetic_boundary` | 0 | 124 | 124 |
| `quantitative_comparison_chains` | 30 | 60 | 90 |
| `quantitative_comparison_chain_determinacy` | 0 | 24 | 24 |
| `temporal_relations` | 7 | 23 | 30 |
| `target_converse` | 4 | 26 | 30 |

## Representative examples (one per suite × rule)

### `agent_properties` · `generic_neutral_frame` (`PC01a`)
- **C0:** Consider the following situation.
- **C1:** Across the hall, Nora faces a lit desk in a room with the door open.
- **C2:** Across the hall, Nora faces a lit desk in a room with the door closed.
- **Canonical T1:** Nora can see the desk.
- **Canonical T2:** Nora cannot see the desk.

### `agent_properties` · `shared_setup_sentence` (`PC01b`)
- **C0:** Maya faces a mug on a table.
- **C1:** Maya faces a mug on a table. A tall wall stands behind the table.
- **C2:** Maya faces a mug on a table. A tall wall stands between Maya and the table.
- **Canonical T1:** Maya can see the mug.
- **Canonical T2:** Maya cannot see the mug.

### `material_dynamics` · `generic_neutral_frame` (`FP01a`)
- **C0:** Consider the following situation.
- **C1:** Maya tips a pitcher of vinegar sideways.
- **C2:** Maya tips a pitcher of molasses sideways.
- **Canonical T1:** The stream creeps out slowly.
- **Canonical T2:** The stream gushes out briskly.

### `material_properties` · `generic_neutral_frame` (`SM01a`)
- **C0:** Consider the following situation.
- **C1:** Maya moves a sample of granite from a tall mug into a wide bowl.
- **C2:** Maya moves a sample of milk from a tall mug into a wide bowl.
- **Canonical T1:** The sample conforms to the walls.
- **Canonical T2:** The sample keeps its fixed shape.

### `physical_dynamics` · `generic_neutral_frame` (`GS01c`)
- **C0:** Consider the following situation.
- **C1:** A steel bolt slips off a high crane hook and has barely cleared the latch.
- **C2:** A steel bolt slips off a high crane hook and has dropped past several floors.
- **Canonical T1:** The bolt falls at a crawl.
- **Canonical T2:** The bolt falls at rapid speed.

### `physical_dynamics` · `shared_setup_sentence` (`GS01a`)
- **C0:** Maya drops a small pebble off a high balcony.
- **C1:** Maya drops a small pebble off a high balcony. It has just left her hand.
- **C2:** Maya drops a small pebble off a high balcony. It is nearly at the ground.
- **Canonical T1:** The pebble is falling fast.
- **Canonical T2:** The pebble is falling slowly.

### `physical_interactions` · `generic_neutral_frame` (`AF01c`)
- **C0:** Consider the following situation.
- **C1:** Holding a sled's handle on ice, Ana makes it glide away from her.
- **C2:** Holding a sled's handle on ice, Ana makes it glide toward her.
- **Canonical T1:** Ana pulled the sled.
- **Canonical T2:** Ana pushed the sled.

### `physical_interactions` · `shared_setup_sentence` (`AF01a`)
- **C0:** A light cart sits before Maya.
- **C1:** A light cart sits before Maya. She pushes it firmly.
- **C2:** A light cart sits before Maya. She pulls it firmly.
- **Canonical T1:** The cart rolls away from Maya.
- **Canonical T2:** The cart rolls toward Maya.

### `physical_relations_fit` · `generic_neutral_frame` (`F01a`)
- **C0:** Consider the following situation.
- **C1:** The bridge sits higher than the top of the truck.
- **C2:** The bridge sits lower than the top of the truck.
- **Canonical T1:** The truck can pass under the bridge.
- **Canonical T2:** The truck cannot pass under the bridge.

### `physical_relations_fit` · `shared_setup_sentence` (`F01d`)
- **C0:** Truck B has the same height as truck A.
- **C1:** Truck B has the same height as truck A. Truck A clears the bridge.
- **C2:** Truck B has the same height as truck A. Truck A does not clear the bridge.
- **Canonical T1:** Truck B can pass under the bridge.
- **Canonical T2:** Truck B cannot pass under the bridge.

### `physical_relations_size` · `generic_neutral_frame` (`S01a`)
- **C0:** Consider the following situation.
- **C1:** The oak plank is longer than the pine plank, while the pine plank is wider than the oak plank.
- **C2:** The pine plank is longer than the oak plank, while the oak plank is wider than the pine plank.
- **Canonical T1:** The oak plank is shorter than the pine plank.
- **Canonical T2:** The pine plank is shorter than the oak plank.

### `physical_relations_size` · `shared_setup_sentence` (`S02c`)
- **C0:** Both vases stand upright on the same flat floor.
- **C1:** Both vases stand upright on the same flat floor. The green vase is shorter than the white vase.
- **C2:** Both vases stand upright on the same flat floor. The white vase is shorter than the green vase.
- **Canonical T1:** The green vase's top sits higher than the white vase's top.
- **Canonical T2:** The green vase's top sits lower than the white vase's top.

### `physical_relations_support` · `generic_neutral_frame` (`G01a`)
- **C0:** Consider the following situation.
- **C1:** Sam sets the red book on the blue book, then lifts the blue book level.
- **C2:** Sam sets the blue book on the red book, then lifts the blue book level.
- **Canonical T1:** The red book rises too.
- **Canonical T2:** The red book stays down.

### `physical_relations_support` · `shared_setup_sentence` (`G01c`)
- **C0:** The red and blue books sit stacked, unattached.
- **C1:** The red and blue books sit stacked, unattached. When Eli lifts the blue book level, the red book stays down.
- **C2:** The red and blue books sit stacked, unattached. When Eli lifts the red book level, the blue book stays down.
- **Canonical T1:** The blue book rested on the red book.
- **Canonical T2:** The red book rested on the blue book.

### `quantitative_additive_updates` · `generic_neutral_frame` (`target_gain__greater_less__both__A_B__plain`)
- **C0:** Consider the following situation.
- **C1:** Alex has 7 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.
- **C2:** Alex has 5 coins; Sam has 8. Alex receives 2 coins from a bank. No other changes occur.
- **Canonical T1:** Alex has fewer coins than Sam.
- **Canonical T2:** Alex has more coins than Sam.

### `quantitative_arithmetic_boundary` · `generic_neutral_frame` (`arithmetic__add_zero__A__greater_less__both__A_B`)
- **C0:** Consider the following situation.
- **C1:** Alex has 8 coins; Sam has 6. Alex receives zero coins from a bank. No other changes occur.
- **C2:** Alex has 4 coins; Sam has 6. Alex receives zero coins from a bank. No other changes occur.
- **Canonical T1:** Alex has fewer coins than Sam.
- **Canonical T2:** Alex has more coins than Sam.

### `quantitative_cardinality_invariance` · `generic_neutral_frame` (`loose_objects__rearrangement__greater_less__both__A_B`)
- **C0:** Consider the following situation.
- **C1:** Alex has 8 buttons; Sam has 6. Alex spreads their buttons across the table.
- **C2:** Alex has 6 buttons; Sam has 8. Alex spreads their buttons across the table.
- **Canonical T1:** Alex has fewer buttons than Sam.
- **Canonical T2:** Alex has more buttons than Sam.

### `quantitative_comparison_chain_determinacy` · `generic_neutral_frame` (`chain_basic__determined_undetermined__strict__greater__rotation0__AB_BC`)
- **C0:** Consider the following situation.
- **C1:** Alex has more coins than Sam. Sam has more coins than Lee.
- **C2:** Alex has more coins than Sam. Lee has more coins than Sam.
- **Canonical T1:** These facts don't tell us how Alex's and Lee's counts compare.
- **Canonical T2:** These facts tell us how Alex's and Lee's counts compare.

### `quantitative_comparison_chains` · `generic_neutral_frame` (`chain_basic__greater_less__strict__both__rotation0__AB_BC`)
- **C0:** Consider the following situation.
- **C1:** Alex has more coins than Sam. Sam has more coins than Lee.
- **C2:** Sam has more coins than Alex. Lee has more coins than Sam.
- **Canonical T1:** Alex has fewer coins than Lee.
- **Canonical T2:** Alex has more coins than Lee.

### `quantitative_comparison_chains` · `shared_setup_sentence` (`chain_basic__greater_less__equal_first__both__rotation0__AB_BC`)
- **C0:** Alex and Sam have equal numbers of coins.
- **C1:** Alex and Sam have equal numbers of coins. Sam has more coins than Lee.
- **C2:** Alex and Sam have equal numbers of coins. Lee has more coins than Sam.
- **Canonical T1:** Alex has fewer coins than Lee.
- **Canonical T2:** Alex has more coins than Lee.

### `quantitative_multiplicative_updates` · `generic_neutral_frame` (`target_double__greater_less__both__A_B`)
- **C0:** Consider the following situation.
- **C1:** Alex has 5 coins; Sam has 8. A bank doubles Alex's coin count. No other changes occur.
- **C2:** Alex has 3 coins; Sam has 8. A bank doubles Alex's coin count. No other changes occur.
- **Canonical T1:** Alex has fewer coins than Sam.
- **Canonical T2:** Alex has more coins than Sam.

### `quantitative_static_cardinality` · `generic_neutral_frame` (`coins_small_gap__digits__offset_0__context_A_B__target_A_B__more_fewer`)
- **C0:** Consider the following situation.
- **C1:** Alex has 8 coins. Sam has 6 coins.
- **C2:** Alex has 6 coins. Sam has 8 coins.
- **Canonical T1:** Alex has fewer coins than Sam.
- **Canonical T2:** Alex has more coins than Sam.

### `quantitative_static_cardinality` · `shared_setup_sentence` (`equal_greater__more__coins_small_gap__digits__offset_0__context_B_A__target_A_B__same_comparative`)
- **C0:** Sam has 6 coins.
- **C1:** Sam has 6 coins. Alex has 6 coins.
- **C2:** Sam has 6 coins. Alex has 8 coins.
- **Canonical T1:** Alex has more coins than Sam.
- **Canonical T2:** Alex has the same number of coins as Sam.

### `social_properties` · `generic_neutral_frame` (`SE01a`)
- **C0:** Consider the following situation.
- **C1:** Maya is outgoing. Friends invite her cycling on her free Sunday.
- **C2:** Maya is introverted. Friends invite her cycling on her free Sunday.
- **Canonical T1:** Maya joins the group ride.
- **Canonical T2:** Maya rides alone instead.

### `social_properties` · `shared_setup_sentence` (`WP02j`)
- **C0:** A beginner misses easy shots on the next court.
- **C1:** A beginner misses easy shots on the next court. Clara is gentle.
- **C2:** A beginner misses easy shots on the next court. Clara is harsh.
- **Canonical T1:** Clara gives an encouraging wave.
- **Canonical T2:** Clara scowls and mocks their swing.

### `social_relations` · `generic_neutral_frame` (`FM01b`)
- **C0:** Consider the following situation.
- **C1:** When Ben shouts down the gym hallway, longtime co-coach Nora turns around.
- **C2:** When Ben shouts down the gym hallway, first-day coach Nora turns around.
- **Canonical T1:** Nora fails to recognize Ben's voice.
- **Canonical T2:** Nora immediately recognizes Ben's voice.

### `social_relations` · `shared_setup_sentence` (`FM01a`)
- **C0:** Leo stops by Maya's desk.
- **C1:** Leo stops by Maya's desk. They have shared an office for years.
- **C2:** Leo stops by Maya's desk. They have never met each other before.
- **Canonical T1:** Maya asks Leo for his name.
- **Canonical T2:** Maya greets Leo by name.

### `target_converse` · `generic_neutral_frame` (`size__S02a__original`)
- **C0:** Consider the following situation.
- **C1:** Lined up side by side at one end, the straight nail sticks out past the brass key.
- **C2:** Lined up side by side at one end, the straight nail stops short of the brass key.
- **Canonical T1:** The brass key is longer than the nail.
- **Canonical T2:** The brass key is shorter than the nail.

### `target_converse` · `shared_setup_sentence` (`size__S04a__original`)
- **C0:** Both balls are solid spheres.
- **C1:** Both balls are solid spheres. The red ball has a smaller circumference than the blue ball.
- **C2:** Both balls are solid spheres. The blue ball has a smaller circumference than the red ball.
- **Canonical T1:** The red ball has a larger diameter than the blue ball.
- **Canonical T2:** The red ball has a smaller diameter than the blue ball.

### `temporal_relations` · `generic_neutral_frame` (`order_static_same_day_am`)
- **C0:** Consider the following situation.
- **C1:** On Tuesday morning, the lecture starts at 9:00 AM and the workshop starts at 11:00 AM.
- **C2:** On Tuesday morning, the lecture starts at 11:00 AM and the workshop starts at 9:00 AM.
- **Canonical T1:** The lecture happens after the workshop.
- **Canonical T2:** The lecture happens before the workshop.

### `temporal_relations` · `shared_setup_sentence` (`order_update_target_crosses`)
- **C0:** On Wednesday, lunch stays at 12:00 PM.
- **C1:** On Wednesday, lunch stays at 12:00 PM. The checkup is moved from 9:00 AM to 3:00 PM.
- **C2:** On Wednesday, lunch stays at 12:00 PM. The checkup is moved from 3:00 PM to 9:00 AM.
- **Canonical T1:** The checkup now happens after lunch.
- **Canonical T2:** The checkup now happens before lunch.

