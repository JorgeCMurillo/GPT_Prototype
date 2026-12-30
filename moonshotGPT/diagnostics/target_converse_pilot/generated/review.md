# Equivalent comparisons

Each row keeps both contexts and the answer key fixed. Read C1 with T1 and C2 with T2.
These are diagnostic variants outside the source benchmark totals.

## size · `S02a`

- **C1** Lined up side by side at one end, the straight nail sticks out past the brass key.
- **C2** Lined up side by side at one end, the straight nail stops short of the brass key.

| Target | Original | Converse |
|---|---|---|
| Target1 | The brass key is shorter than the nail. | The nail is longer than the brass key. |
| Target2 | The brass key is longer than the nail. | The nail is shorter than the brass key. |

## size · `S04a`

- **C1** Both balls are solid spheres. The red ball has a smaller circumference than the blue ball.
- **C2** Both balls are solid spheres. The blue ball has a smaller circumference than the red ball.

| Target | Original | Converse |
|---|---|---|
| Target1 | The red ball has a smaller diameter than the blue ball. | The blue ball has a larger diameter than the red ball. |
| Target2 | The red ball has a larger diameter than the blue ball. | The blue ball has a smaller diameter than the red ball. |

## size · `S05a`

- **C1** Laid flat without folding, the red towel completely covers the blue towel with extra cloth sticking out.
- **C2** Laid flat without folding, the blue towel completely covers the red towel with extra cloth sticking out.

| Target | Original | Converse |
|---|---|---|
| Target1 | The blue towel has a smaller surface area than the red towel. | The red towel has a larger surface area than the blue towel. |
| Target2 | The blue towel has a larger surface area than the red towel. | The red towel has a smaller surface area than the blue towel. |

## size · `S09n`

- **C1** The solid bronze cube's edges are shorter than the solid iron cube's edges.
- **C2** The solid bronze cube's edges are longer than the solid iron cube's edges.

| Target | Original | Converse |
|---|---|---|
| Target1 | The bronze cube takes up less space than the iron cube. | The iron cube takes up more space than the bronze cube. |
| Target2 | The bronze cube takes up more space than the iron cube. | The iron cube takes up less space than the bronze cube. |

## spatial · `above_below__kitchen_shelves`

- **C1** The mug sits on the top kitchen shelf. The bowl sits on the bottom shelf.
- **C2** The mug sits on the bottom kitchen shelf. The bowl sits on the top shelf.

| Target | Original | Converse |
|---|---|---|
| Target1 | The mug is above the bowl. | The bowl is below the mug. |
| Target2 | The mug is below the bowl. | The bowl is above the mug. |

## spatial · `left_right__classroom_table`

- **C1** The backpack sits at the left end of the classroom table and the lunchbox at the right end.
- **C2** The backpack sits at the right end of the classroom table and the lunchbox at the left end.

| Target | Original | Converse |
|---|---|---|
| Target1 | The backpack is to the left of the lunchbox. | The lunchbox is to the right of the backpack. |
| Target2 | The backpack is to the right of the lunchbox. | The lunchbox is to the left of the backpack. |

## spatial · `north_south__school_buildings`

- **C1** On the school map, the buildings along one straight path run from south to north: library, gym, cafeteria.
- **C2** On the school map, the buildings along one straight path run from south to north: cafeteria, gym, library.

| Target | Original | Converse |
|---|---|---|
| Target1 | The cafeteria is north of the library. | The library is south of the cafeteria. |
| Target2 | The cafeteria is south of the library. | The library is north of the cafeteria. |

## spatial · `east_west__woodland_map`

- **C1** On the woodland map, landmarks along one straight trail run from west to east: cabin, pond, campsite.
- **C2** On the woodland map, landmarks along one straight trail run from west to east: campsite, pond, cabin.

| Target | Original | Converse |
|---|---|---|
| Target1 | The campsite is east of the cabin. | The cabin is west of the campsite. |
| Target2 | The campsite is west of the cabin. | The cabin is east of the campsite. |

## temporal · `order_static_same_day_am`

- **C1** On Tuesday morning, the lecture starts at 9:00 AM and the workshop starts at 11:00 AM.
- **C2** On Tuesday morning, the lecture starts at 11:00 AM and the workshop starts at 9:00 AM.

| Target | Original | Converse |
|---|---|---|
| Target1 | The lecture happens before the workshop. | The workshop happens after the lecture. |
| Target2 | The lecture happens after the workshop. | The workshop happens before the lecture. |

## temporal · `order_periodic_midnight_wrap`

- **C1** During one overnight shift running from 10:00 PM to 4:00 AM, the inspection happens at 1:00 AM and the delivery happens at 11:00 PM.
- **C2** During one overnight shift running from 10:00 PM to 4:00 AM, the inspection happens at 11:00 PM and the delivery happens at 1:00 AM.

| Target | Original | Converse |
|---|---|---|
| Target1 | The inspection happens after the delivery. | The delivery happens before the inspection. |
| Target2 | The inspection happens before the delivery. | The delivery happens after the inspection. |

## temporal · `duration_explicit_mixed_units`

- **C1** At the festival, the movie lasted 90 minutes and the play lasted 2 hours.
- **C2** At the festival, the movie lasted 2 hours and the play lasted 90 minutes.

| Target | Original | Converse |
|---|---|---|
| Target1 | The movie was shorter than the play. | The play was longer than the movie. |
| Target2 | The movie was longer than the play. | The play was shorter than the movie. |

## temporal · `duration_clock_intervals`

- **C1** The seminar ran from 9:00 AM to 10:30 AM. The tour ran from 2:00 PM to 2:45 PM.
- **C2** The seminar ran from 9:00 AM to 9:45 AM. The tour ran from 2:00 PM to 3:30 PM.

| Target | Original | Converse |
|---|---|---|
| Target1 | The seminar was longer than the tour. | The tour was shorter than the seminar. |
| Target2 | The seminar was shorter than the tour. | The tour was longer than the seminar. |

## quantitative · `chain_basic__greater_less__strict__both__rotation0__AB_BC`

- **C1** Alex has more coins than Sam. Sam has more coins than Lee.
- **C2** Sam has more coins than Alex. Lee has more coins than Sam.

| Target | Original | Converse |
|---|---|---|
| Target1 | Alex has more coins than Lee. | Lee has fewer coins than Alex. |
| Target2 | Alex has fewer coins than Lee. | Lee has more coins than Alex. |

## quantitative · `chain_basic__greater_less__equal_first__both__rotation0__AB_BC`

- **C1** Alex and Sam have equal numbers of coins. Sam has more coins than Lee.
- **C2** Alex and Sam have equal numbers of coins. Lee has more coins than Sam.

| Target | Original | Converse |
|---|---|---|
| Target1 | Alex has more coins than Lee. | Lee has fewer coins than Alex. |
| Target2 | Alex has fewer coins than Lee. | Lee has more coins than Alex. |

## quantitative · `chain_basic__greater_less__equal_second__both__rotation0__AB_BC`

- **C1** Alex has more coins than Sam. Sam and Lee have equal numbers of coins.
- **C2** Sam has more coins than Alex. Sam and Lee have equal numbers of coins.

| Target | Original | Converse |
|---|---|---|
| Target1 | Alex has more coins than Lee. | Lee has fewer coins than Alex. |
| Target2 | Alex has fewer coins than Lee. | Lee has more coins than Alex. |
