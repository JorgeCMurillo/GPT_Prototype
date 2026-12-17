# Everyday spatial scenes: first batch

35 matched pairs; five per relation; 140 derived True/False judgments.

All pairs: C1 supports T1 and contradicts T2; C2 supports T2 and contradicts T1.
Proposed data, not yet user-reviewed, assigned to a split, or evaluated.

## above / below

### 01. Kitchen shelves

**ID:** `above_below__kitchen_shelves`  
**Setting:** home · **Family:** `static_placement`

**C1:** The mug sits on the top kitchen shelf. The bowl sits on the bottom shelf.

**C2:** The mug sits on the bottom kitchen shelf. The bowl sits on the top shelf.

**T1:** The mug is above the bowl.

**T2:** The mug is below the bowl.

**Why:** C1 places the mug higher than the bowl; C2 places it lower.

### 02. Classroom book

**ID:** `above_below__classroom_book`  
**Setting:** school · **Family:** `target_crosses`

**C1:** The book is moved from the bottom classroom shelf to the top shelf. The clock stays on the middle shelf.

**C2:** The book is moved from the top classroom shelf to the bottom shelf. The clock stays on the middle shelf.

**T1:** The book is above the clock.

**T2:** The book is below the clock.

**Why:** The book crosses the fixed middle reference, ending above it in C1 and below it in C2.

### 03. Woodland sign

**ID:** `above_below__woodland_sign`  
**Setting:** woods · **Family:** `reference_crosses`

**C1:** The trail sign stays fixed halfway up the tree. A bird flies from a branch above the sign to a branch below it.

**C2:** The trail sign stays fixed halfway up the tree. A bird flies from a branch below the sign to a branch above it.

**T1:** The trail sign is above the bird.

**T2:** The trail sign is below the bird.

**Why:** The stationary subject is above the final bird position in C1 and below it in C2.

### 04. Toy shelves

**ID:** `above_below__toy_shelves`  
**Setting:** home · **Family:** `target_moves_without_crossing`

**C1:** The toy is moved from the middle shelf to the top shelf. The vase stays on the bottom shelf.

**C2:** The toy is moved from the bottom shelf to the middle shelf. The vase stays on the top shelf.

**T1:** The toy is above the vase.

**T2:** The toy is below the vase.

**Why:** Both movements are upward; final relative height is above in C1 and below in C2.

### 05. Park birds

**ID:** `above_below__park_birds`  
**Setting:** park · **Family:** `both_move`

**C1:** The robin flies from the bottom branch to the top branch. The sparrow flies from the top branch to the bottom branch.

**C2:** The robin flies from the top branch to the bottom branch. The sparrow flies from the bottom branch to the top branch.

**T1:** The robin is above the sparrow.

**T2:** The robin is below the sparrow.

**Why:** The birds exchange heights; the robin finishes higher in C1 and lower in C2.

## left / right

### 06. Classroom table

**ID:** `left_right__classroom_table`  
**Setting:** school · **Family:** `static_placement`

**C1:** The backpack sits at the left end of the classroom table and the lunchbox at the right end.

**C2:** The backpack sits at the right end of the classroom table and the lunchbox at the left end.

**T1:** The backpack is to the left of the lunchbox.

**T2:** The backpack is to the right of the lunchbox.

**Why:** The backpack and lunchbox occupy opposite table ends under the shared fixed viewpoint.

### 07. Park bench ball

**ID:** `left_right__park_bench_ball`  
**Setting:** park · **Family:** `target_crosses`

**C1:** On the park bench, the ball is moved from the right end to the left end. The bag stays in the middle.

**C2:** On the park bench, the ball is moved from the left end to the right end. The bag stays in the middle.

**T1:** The ball is to the left of the bag.

**T2:** The ball is to the right of the bag.

**Why:** The ball crosses the stationary bag and ends at the stated bench end.

### 08. Kitchen plate

**ID:** `left_right__kitchen_plate`  
**Setting:** home · **Family:** `reference_crosses`

**C1:** On the kitchen counter, the plate stays in the middle. The cup is moved from the left end to the right end.

**C2:** On the kitchen counter, the plate stays in the middle. The cup is moved from the right end to the left end.

**T1:** The plate is to the left of the cup.

**T2:** The plate is to the right of the cup.

**Why:** The reference cup moves; the stationary plate ends left of it in C1 and right of it in C2.

### 09. Classroom eraser

**ID:** `left_right__classroom_eraser`  
**Setting:** school · **Family:** `target_moves_without_crossing`

**C1:** On the classroom desk, the eraser is moved from the left end to the middle. The pencil stays at the right end.

**C2:** On the classroom desk, the eraser is moved from the middle to the right end. The pencil stays at the left end.

**T1:** The eraser is to the left of the pencil.

**T2:** The eraser is to the right of the pencil.

**Why:** Both movements are rightward without crossing; the final ordering differs.

### 10. Home sofa cushions

**ID:** `left_right__home_sofa_cushions`  
**Setting:** home · **Family:** `both_move`

**C1:** On the sofa, the red cushion is moved from the right end to the left end. The blue cushion is moved from the left end to the right end.

**C2:** On the sofa, the red cushion is moved from the left end to the right end. The blue cushion is moved from the right end to the left end.

**T1:** The red cushion is to the left of the blue cushion.

**T2:** The red cushion is to the right of the blue cushion.

**Why:** The cushions exchange ends; the fixed viewpoint does not change.

## north / south

### 11. School buildings

**ID:** `north_south__school_buildings`  
**Setting:** school · **Family:** `static_placement`

**C1:** On the school map, the buildings along one straight path run from south to north: library, gym, cafeteria.

**C2:** On the school map, the buildings along one straight path run from south to north: cafeteria, gym, library.

**T1:** The cafeteria is north of the library.

**T2:** The cafeteria is south of the library.

**Why:** The explicitly ordered map locations determine the cardinal relation.

### 12. Walking past library

**ID:** `north_south__walking_past_library`  
**Setting:** walking · **Family:** `target_crosses`

**C1:** Nora starts south of the library and walks straight north past it, stopping on its other side.

**C2:** Nora starts north of the library and walks straight south past it, stopping on its other side.

**T1:** Nora is north of the library.

**T2:** Nora is south of the library.

**Why:** Nora crosses the fixed library location on the north-south axis.

### 13. Woodland walker

**ID:** `north_south__woodland_walker`  
**Setting:** woods · **Family:** `reference_crosses`

**C1:** Maya stays at the trail sign. Leo starts north of her and walks straight south past her.

**C2:** Maya stays at the trail sign. Leo starts south of her and walks straight north past her.

**T1:** Maya is north of Leo.

**T2:** Maya is south of Leo.

**Why:** The moving reference ends south of Maya in C1 and north of her in C2.

### 14. Park fountain approach

**ID:** `north_south__park_fountain_approach`  
**Setting:** park · **Family:** `target_moves_without_crossing`

**C1:** Ben starts north of the fountain. He walks straight toward it but stops before reaching it.

**C2:** Ben starts south of the fountain. He walks straight toward it but stops before reaching it.

**T1:** Ben is north of the fountain.

**T2:** Ben is south of the fountain.

**Why:** Approaching without reaching preserves the initial side in both contexts.

### 15. School path swap

**ID:** `north_south__school_path_swap`  
**Setting:** school · **Family:** `both_move`

**C1:** Ava stands south of Ben on the school path. They swap positions.

**C2:** Ava stands north of Ben on the school path. They swap positions.

**T1:** Ava is north of Ben.

**T2:** Ava is south of Ben.

**Why:** Swapping positions reverses the initial north-south order.

## east / west

### 16. Woodland map

**ID:** `east_west__woodland_map`  
**Setting:** woods · **Family:** `static_placement`

**C1:** On the woodland map, landmarks along one straight trail run from west to east: cabin, pond, campsite.

**C2:** On the woodland map, landmarks along one straight trail run from west to east: campsite, pond, cabin.

**T1:** The campsite is east of the cabin.

**T2:** The campsite is west of the cabin.

**Why:** The explicitly ordered map locations determine the cardinal relation.

### 17. Driving past station

**ID:** `east_west__driving_past_station`  
**Setting:** driving · **Family:** `target_crosses`

**C1:** The car starts west of the station and drives straight east past it, stopping on its other side.

**C2:** The car starts east of the station and drives straight west past it, stopping on its other side.

**T1:** The car is east of the station.

**T2:** The car is west of the station.

**Why:** The car crosses the station location on the east-west axis.

### 18. Park cyclist

**ID:** `east_west__park_cyclist`  
**Setting:** park · **Family:** `reference_crosses`

**C1:** Maya stays at the park gate. Leo starts east of her and cycles straight west past her.

**C2:** Maya stays at the park gate. Leo starts west of her and cycles straight east past her.

**T1:** Maya is east of Leo.

**T2:** Maya is west of Leo.

**Why:** The moving reference ends west of Maya in C1 and east of her in C2.

### 19. Walking to bakery

**ID:** `east_west__walking_to_bakery`  
**Setting:** walking · **Family:** `target_moves_without_crossing`

**C1:** Nora starts east of the bakery. She walks straight toward it but stops before reaching it.

**C2:** Nora starts west of the bakery. She walks straight toward it but stops before reaching it.

**T1:** Nora is east of the bakery.

**T2:** Nora is west of the bakery.

**Why:** Approaching without reaching preserves the initial east-west side.

### 20. School courtyard swap

**ID:** `east_west__school_courtyard_swap`  
**Setting:** school · **Family:** `both_move`

**C1:** Ava stands west of Ben in the school courtyard. They swap positions.

**C2:** Ava stands east of Ben in the school courtyard. They swap positions.

**T1:** Ava is east of Ben.

**T2:** Ava is west of Ben.

**Why:** Swapping positions reverses the initial east-west order.

## close / far

### 21. Park playing field

**ID:** `close_far__park_playing_field`  
**Setting:** park · **Family:** `endpoint_placement`

**C1:** Maya stands at one end of a large playing field. The ball rests at her feet.

**C2:** Maya stands at one end of a large playing field. The ball rests at the opposite end.

**T1:** The ball is close to Maya.

**T2:** The ball is far from Maya.

**Why:** At her feet supports close; the opposite end of a large field supports far under the existing qualitative convention.

### 22. School hallway

**ID:** `close_far__school_hallway`  
**Setting:** school · **Family:** `endpoint_placement`

**C1:** Ben stands at one end of a long school hallway. His backpack rests at his feet.

**C2:** Ben stands at one end of a long school hallway. His backpack rests at the opposite end.

**T1:** The backpack is close to Ben.

**T2:** The backpack is far from Ben.

**Why:** At his feet versus the opposite end of a long hallway supplies the distance contrast.

### 23. Woodland clearing

**ID:** `close_far__woodland_clearing`  
**Setting:** woods · **Family:** `endpoint_placement`

**C1:** Ana stands at one edge of a wide clearing. Her water bottle rests at her feet.

**C2:** Ana stands at one edge of a wide clearing. Her water bottle rests at the opposite edge.

**T1:** The water bottle is close to Ana.

**T2:** The water bottle is far from Ana.

**Why:** At her feet versus the opposite edge of a wide clearing supplies the distance contrast.

### 24. Home backyard

**ID:** `close_far__home_backyard`  
**Setting:** home · **Family:** `endpoint_placement`

**C1:** Leo stands at one end of a large backyard. His toy truck rests at his feet.

**C2:** Leo stands at one end of a large backyard. His toy truck rests at the opposite end.

**T1:** The toy truck is close to Leo.

**T2:** The toy truck is far from Leo.

**Why:** At his feet versus the opposite end of a large backyard supplies the distance contrast.

### 25. Driving parking area

**ID:** `close_far__driving_parking_area`  
**Setting:** driving · **Family:** `endpoint_placement`

**C1:** The car is parked at one end of a large parking area. A traffic cone stands beside its front bumper.

**C2:** The car is parked at one end of a large parking area. A traffic cone stands at the opposite end.

**T1:** The traffic cone is close to the car.

**T2:** The traffic cone is far from the car.

**Why:** Beside the bumper versus the opposite end of a large parking area supplies the distance contrast.

## closer / farther

### 26. Walking to bench

**ID:** `closer_farther__walking_to_bench`  
**Setting:** walking · **Family:** `person_moves_reference_stationary`

**C1:** Maya walks straight toward the park bench and stops before reaching it. The bench stays in place.

**C2:** Maya walks straight away from the park bench. The bench stays in place.

**T1:** Maya is now closer to the bench than before.

**T2:** Maya is now farther from the bench than before.

**Why:** Motion toward a fixed reference without overshoot decreases distance; motion away increases it.

### 27. Car and parked van

**ID:** `closer_farther__car_and_parked_van`  
**Setting:** driving · **Family:** `target_moves_reference_stationary`

**C1:** The car drives straight toward the van and stops before reaching it. The van remains parked.

**C2:** The car drives straight away from the van. The van remains parked.

**T1:** The car is now closer to the van than before.

**T2:** The car is now farther from the van than before.

**Why:** Only the car moves; its separation from the stationary van decreases in C1 and increases in C2.

### 28. School ball roll

**ID:** `closer_farther__school_ball_roll`  
**Setting:** school · **Family:** `reference_object_moves`

**C1:** Ben stays still in the schoolyard. A ball rolls straight toward him and stops before reaching him.

**C2:** Ben stays still in the schoolyard. A ball rolls straight away from him.

**T1:** Ben is now closer to the ball than before.

**T2:** Ben is now farther from the ball than before.

**Why:** The stationary subject becomes closer or farther because the reference ball moves.

### 29. Home hallway walkers

**ID:** `closer_farther__home_hallway_walkers`  
**Setting:** home · **Family:** `both_move`

**C1:** Ana and Leo stand apart in a straight hallway. They walk directly toward each other and both stop before meeting.

**C2:** Ana and Leo stand apart in a straight hallway. They walk directly away from each other.

**T1:** Ana is now closer to Leo than before.

**T2:** Ana is now farther from Leo than before.

**Why:** Approaching without meeting decreases separation; moving directly apart increases it.

### 30. Woodland distance

**ID:** `closer_farther__woodland_distance`  
**Setting:** woods · **Family:** `explicit_distance_comparison`

**C1:** Nora was three metres from the trail sign. She is now one metre from it. The sign stays fixed.

**C2:** Nora was one metre from the trail sign. She is now three metres from it. The sign stays fixed.

**T1:** Nora is now closer to the trail sign than before.

**T2:** Nora is now farther from the trail sign than before.

**Why:** Three to one decreases distance; one to three increases it.

## front / behind

### 31. Woodland sign facing

**ID:** `front_behind__woodland_sign_facing`  
**Setting:** woods · **Family:** `static_placement`

**C1:** Ana stands between Leo and the trail sign. Leo faces the sign.

**C2:** Ana stands on the other side of Leo from the trail sign. Leo faces the sign.

**T1:** Ana is in front of Leo.

**T2:** Ana is behind Leo.

**Why:** Ana is on the facing side of Leo in C1 and the opposite side in C2.

### 32. School line crossing

**ID:** `front_behind__school_line_crossing`  
**Setting:** school · **Family:** `target_crosses`

**C1:** Maya starts behind Ben and walks straight past him to his other side. Ben stays still, facing the classroom door.

**C2:** Maya starts in front of Ben and walks straight past him to his other side. Ben stays still, facing the classroom door.

**T1:** Maya is in front of Ben.

**T2:** Maya is behind Ben.

**Why:** Maya crosses Ben while his position and facing remain fixed.

### 33. Park reference walk

**ID:** `front_behind__park_reference_walk`  
**Setting:** park · **Family:** `reference_crosses`

**C1:** Ana stays still. Leo starts with his back to her and walks straight backward past her without turning.

**C2:** Ana stays still. Leo starts facing her and walks straight past her without turning.

**T1:** Ana is in front of Leo.

**T2:** Ana is behind Leo.

**Why:** Leo crosses Ana in both contexts without turning: backward motion puts her in front of him; forward motion puts her behind him.

### 34. Home door approach

**ID:** `front_behind__home_door_approach`  
**Setting:** home · **Family:** `target_moves_without_crossing`

**C1:** Maya stands in front of Ben. She walks straight toward him but stops before reaching him. Ben stays still, facing the front door.

**C2:** Maya stands behind Ben. She walks straight toward him but stops before reaching him. Ben stays still, facing the front door.

**T1:** Maya is in front of Ben.

**T2:** Maya is behind Ben.

**Why:** Approaching without crossing preserves the initial relation to the fixed facing reference.

### 35. Walking together

**ID:** `front_behind__walking_together`  
**Setting:** walking · **Family:** `both_move`

**C1:** Ana stands in front of Leo. Both walk north for the same distance. Leo faces north throughout.

**C2:** Ana stands behind Leo. Both walk north for the same distance. Leo faces north throughout.

**T1:** Ana is in front of Leo.

**T2:** Ana is behind Leo.

**Why:** Equal translation and unchanged reference facing preserve the initial front/behind relation.
