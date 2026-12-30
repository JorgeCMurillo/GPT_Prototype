#!/usr/bin/env python3
"""Curated first batch of everyday spatial pairs; Python standard library only."""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'generated'
VERSION = '1.1'
PROMPT = 'Context: {{Ci}}\nStatement: {{Tj}}\nBased on the context, the statement is\n'
SCENES = []


def add(category, name, setting, family, frame, c1, c2, t1, t2, rationale):
    scene_id = f'{category}__{name}'
    SCENES.append(dict(
        probe_id=scene_id, probe_version=VERSION, category=category,
        scene_cluster_id=scene_id, split_group_id=scene_id,
        template_id=scene_id, case_id=name, setting=setting,
        event_family=family, reference_frame=frame,
        evidence_type='everyday_scene', evidence_format='everyday_scene',
        length_band='compact', context_entity_order='natural_uncontrolled',
        target_entity_order='target_first',
        Context1=c1, Context2=c2, Target1=t1, Target2=t2,
        correct_target_for_context1='Target1',
        correct_target_for_context2='Target2',
        gold_rationale=rationale, split='unassigned',
        manual_review_status='pending',
    ))


# Above/below: static, target crossing, reference crossing, no crossing, both move.
add('above_below', 'kitchen_shelves', 'home', 'static_placement', 'upright_vertical',
    'The mug sits on the top kitchen shelf. The bowl sits on the bottom shelf.',
    'The mug sits on the bottom kitchen shelf. The bowl sits on the top shelf.',
    'The mug is above the bowl.', 'The mug is below the bowl.',
    'C1 places the mug higher than the bowl; C2 places it lower.')
add('above_below', 'classroom_book', 'school', 'target_crosses', 'upright_vertical',
    'The book is moved from the bottom classroom shelf to the top shelf. The clock stays on the middle shelf.',
    'The book is moved from the top classroom shelf to the bottom shelf. The clock stays on the middle shelf.',
    'The book is above the clock.', 'The book is below the clock.',
    'The book crosses the fixed middle reference, ending above it in C1 and below it in C2.')
add('above_below', 'woodland_sign', 'woods', 'reference_crosses', 'upright_vertical',
    'The trail sign stays fixed halfway up the tree. A bird flies from a branch above the sign to a branch below it.',
    'The trail sign stays fixed halfway up the tree. A bird flies from a branch below the sign to a branch above it.',
    'The trail sign is above the bird.', 'The trail sign is below the bird.',
    'The stationary subject is above the final bird position in C1 and below it in C2.')
add('above_below', 'toy_shelves', 'home', 'target_moves_without_crossing', 'upright_vertical',
    'The toy is moved from the middle shelf to the top shelf. The vase stays on the bottom shelf.',
    'The toy is moved from the bottom shelf to the middle shelf. The vase stays on the top shelf.',
    'The toy is above the vase.', 'The toy is below the vase.',
    'Both movements are upward; final relative height is above in C1 and below in C2.')
add('above_below', 'park_birds', 'park', 'both_move', 'upright_vertical',
    'The robin flies from the bottom branch to the top branch. The sparrow flies from the top branch to the bottom branch.',
    'The robin flies from the top branch to the bottom branch. The sparrow flies from the bottom branch to the top branch.',
    'The robin is above the sparrow.', 'The robin is below the sparrow.',
    'The birds exchange heights; the robin finishes higher in C1 and lower in C2.')

# Left/right assumes one shared fixed viewpoint, without a repeated viewing cue.
add('left_right', 'classroom_table', 'school', 'static_placement', 'implicit_fixed_view',
    'The backpack sits at the left end of the classroom table and the lunchbox at the right end.',
    'The backpack sits at the right end of the classroom table and the lunchbox at the left end.',
    'The backpack is to the left of the lunchbox.', 'The backpack is to the right of the lunchbox.',
    'The backpack and lunchbox occupy opposite table ends under the shared fixed viewpoint.')
add('left_right', 'park_bench_ball', 'park', 'target_crosses', 'implicit_fixed_view',
    'On the park bench, the ball is moved from the right end to the left end. The bag stays in the middle.',
    'On the park bench, the ball is moved from the left end to the right end. The bag stays in the middle.',
    'The ball is to the left of the bag.', 'The ball is to the right of the bag.',
    'The ball crosses the stationary bag and ends at the stated bench end.')
add('left_right', 'kitchen_plate', 'home', 'reference_crosses', 'implicit_fixed_view',
    'On the kitchen counter, the plate stays in the middle. The cup is moved from the left end to the right end.',
    'On the kitchen counter, the plate stays in the middle. The cup is moved from the right end to the left end.',
    'The plate is to the left of the cup.', 'The plate is to the right of the cup.',
    'The reference cup moves; the stationary plate ends left of it in C1 and right of it in C2.')
add('left_right', 'classroom_eraser', 'school', 'target_moves_without_crossing', 'implicit_fixed_view',
    'On the classroom desk, the eraser is moved from the left end to the middle. The pencil stays at the right end.',
    'On the classroom desk, the eraser is moved from the middle to the right end. The pencil stays at the left end.',
    'The eraser is to the left of the pencil.', 'The eraser is to the right of the pencil.',
    'Both movements are rightward without crossing; the final ordering differs.')
add('left_right', 'home_sofa_cushions', 'home', 'both_move', 'implicit_fixed_view',
    'On the sofa, the red cushion is moved from the right end to the left end. The blue cushion is moved from the left end to the right end.',
    'On the sofa, the red cushion is moved from the left end to the right end. The blue cushion is moved from the right end to the left end.',
    'The red cushion is to the left of the blue cushion.', 'The red cushion is to the right of the blue cushion.',
    'The cushions exchange ends; the fixed viewpoint does not change.')

# Cardinal scenes use explicit compass relations and straight paths.
add('north_south', 'school_buildings', 'school', 'static_placement', 'compass',
    'On the school map, the buildings along one straight path run from south to north: library, gym, cafeteria.',
    'On the school map, the buildings along one straight path run from south to north: cafeteria, gym, library.',
    'The cafeteria is north of the library.', 'The cafeteria is south of the library.',
    'The explicitly ordered map locations determine the cardinal relation.')
add('north_south', 'walking_past_library', 'walking', 'target_crosses', 'compass',
    'Nora starts south of the library and walks straight north past it, stopping on its other side.',
    'Nora starts north of the library and walks straight south past it, stopping on its other side.',
    'Nora is north of the library.', 'Nora is south of the library.',
    'Nora crosses the fixed library location on the north-south axis.')
add('north_south', 'woodland_walker', 'woods', 'reference_crosses', 'compass',
    'Maya stays at the trail sign. Leo starts north of her and walks straight south past her.',
    'Maya stays at the trail sign. Leo starts south of her and walks straight north past her.',
    'Maya is north of Leo.', 'Maya is south of Leo.',
    'The moving reference ends south of Maya in C1 and north of her in C2.')
add('north_south', 'park_fountain_approach', 'park', 'target_moves_without_crossing', 'compass',
    'Ben starts north of the fountain. He walks straight toward it but stops before reaching it.',
    'Ben starts south of the fountain. He walks straight toward it but stops before reaching it.',
    'Ben is north of the fountain.', 'Ben is south of the fountain.',
    'Approaching without reaching preserves the initial side in both contexts.')
add('north_south', 'school_path_swap', 'school', 'both_move', 'compass',
    'Ava stands south of Ben on the school path. They swap positions.',
    'Ava stands north of Ben on the school path. They swap positions.',
    'Ava is north of Ben.', 'Ava is south of Ben.',
    'Swapping positions reverses the initial north-south order.')

add('east_west', 'woodland_map', 'woods', 'static_placement', 'compass',
    'On the woodland map, landmarks along one straight trail run from west to east: cabin, pond, campsite.',
    'On the woodland map, landmarks along one straight trail run from west to east: campsite, pond, cabin.',
    'The campsite is east of the cabin.', 'The campsite is west of the cabin.',
    'The explicitly ordered map locations determine the cardinal relation.')
add('east_west', 'driving_past_station', 'driving', 'target_crosses', 'compass',
    'The car starts west of the station and drives straight east past it, stopping on its other side.',
    'The car starts east of the station and drives straight west past it, stopping on its other side.',
    'The car is east of the station.', 'The car is west of the station.',
    'The car crosses the station location on the east-west axis.')
add('east_west', 'park_cyclist', 'park', 'reference_crosses', 'compass',
    'Maya stays at the park gate. Leo starts east of her and cycles straight west past her.',
    'Maya stays at the park gate. Leo starts west of her and cycles straight east past her.',
    'Maya is east of Leo.', 'Maya is west of Leo.',
    'The moving reference ends west of Maya in C1 and east of her in C2.')
add('east_west', 'walking_to_bakery', 'walking', 'target_moves_without_crossing', 'compass',
    'Nora starts east of the bakery. She walks straight toward it but stops before reaching it.',
    'Nora starts west of the bakery. She walks straight toward it but stops before reaching it.',
    'Nora is east of the bakery.', 'Nora is west of the bakery.',
    'Approaching without reaching preserves the initial east-west side.')
add('east_west', 'school_courtyard_swap', 'school', 'both_move', 'compass',
    'Ava stands west of Ben in the school courtyard. They swap positions.',
    'Ava stands east of Ben in the school courtyard. They swap positions.',
    'Ava is east of Ben.', 'Ava is west of Ben.',
    'Swapping positions reverses the initial east-west order.')

# Close/far retains the existing qualitative endpoint-placement convention.
# Settings are separate scene instances of this shared reasoning template.
add('close_far', 'park_playing_field', 'park', 'endpoint_placement', 'physical_separation',
    'Maya stands at one end of a large playing field. The ball rests at her feet.',
    'Maya stands at one end of a large playing field. The ball rests at the opposite end.',
    'The ball is close to Maya.', 'The ball is far from Maya.',
    'At her feet supports close; the opposite end of a large field supports far under the existing qualitative convention.')
add('close_far', 'school_hallway', 'school', 'endpoint_placement', 'physical_separation',
    'Ben stands at one end of a long school hallway. His backpack rests at his feet.',
    'Ben stands at one end of a long school hallway. His backpack rests at the opposite end.',
    'The backpack is close to Ben.', 'The backpack is far from Ben.',
    'At his feet versus the opposite end of a long hallway supplies the distance contrast.')
add('close_far', 'woodland_clearing', 'woods', 'endpoint_placement', 'physical_separation',
    'Ana stands at one edge of a wide clearing. Her water bottle rests at her feet.',
    'Ana stands at one edge of a wide clearing. Her water bottle rests at the opposite edge.',
    'The water bottle is close to Ana.', 'The water bottle is far from Ana.',
    'At her feet versus the opposite edge of a wide clearing supplies the distance contrast.')
add('close_far', 'home_backyard', 'home', 'endpoint_placement', 'physical_separation',
    'Leo stands at one end of a large backyard. His toy truck rests at his feet.',
    'Leo stands at one end of a large backyard. His toy truck rests at the opposite end.',
    'The toy truck is close to Leo.', 'The toy truck is far from Leo.',
    'At his feet versus the opposite end of a large backyard supplies the distance contrast.')
add('close_far', 'driving_parking_area', 'driving', 'endpoint_placement', 'physical_separation',
    'The car is parked at one end of a large parking area. A traffic cone stands beside its front bumper.',
    'The car is parked at one end of a large parking area. A traffic cone stands at the opposite end.',
    'The traffic cone is close to the car.', 'The traffic cone is far from the car.',
    'Beside the bumper versus the opposite end of a large parking area supplies the distance contrast.')

add('closer_farther', 'walking_to_bench', 'walking', 'person_moves_reference_stationary', 'physical_separation',
    'Maya walks straight toward the park bench and stops before reaching it. The bench stays in place.',
    'Maya walks straight away from the park bench. The bench stays in place.',
    'Maya is now closer to the bench than before.', 'Maya is now farther from the bench than before.',
    'Motion toward a fixed reference without overshoot decreases distance; motion away increases it.')
add('closer_farther', 'car_and_parked_van', 'driving', 'target_moves_reference_stationary', 'physical_separation',
    'The car drives straight toward the van and stops before reaching it. The van remains parked.',
    'The car drives straight away from the van. The van remains parked.',
    'The car is now closer to the van than before.', 'The car is now farther from the van than before.',
    'Only the car moves; its separation from the stationary van decreases in C1 and increases in C2.')
add('closer_farther', 'school_ball_roll', 'school', 'reference_object_moves', 'physical_separation',
    'Ben stays still in the schoolyard. A ball rolls straight toward him and stops before reaching him.',
    'Ben stays still in the schoolyard. A ball rolls straight away from him.',
    'Ben is now closer to the ball than before.', 'Ben is now farther from the ball than before.',
    'The stationary subject becomes closer or farther because the reference ball moves.')
add('closer_farther', 'home_hallway_walkers', 'home', 'both_move', 'physical_separation',
    'Ana and Leo stand apart in a straight hallway. They walk directly toward each other and both stop before meeting.',
    'Ana and Leo stand apart in a straight hallway. They walk directly away from each other.',
    'Ana is now closer to Leo than before.', 'Ana is now farther from Leo than before.',
    'Approaching without meeting decreases separation; moving directly apart increases it.')
add('closer_farther', 'woodland_distance', 'woods', 'explicit_distance_comparison', 'physical_separation',
    'Nora was three metres from the trail sign. She is now one metre from it. The sign stays fixed.',
    'Nora was one metre from the trail sign. She is now three metres from it. The sign stays fixed.',
    'Nora is now closer to the trail sign than before.', 'Nora is now farther from the trail sign than before.',
    'Three to one decreases distance; one to three increases it.')

# Front/behind always refers to the named reference person's facing.
add('front_behind', 'woodland_sign_facing', 'woods', 'static_placement', 'reference_person_facing',
    'Ana stands between Leo and the trail sign. Leo faces the sign.',
    'Ana stands on the other side of Leo from the trail sign. Leo faces the sign.',
    'Ana is in front of Leo.', 'Ana is behind Leo.',
    'Ana is on the facing side of Leo in C1 and the opposite side in C2.')
add('front_behind', 'school_line_crossing', 'school', 'target_crosses', 'reference_person_facing',
    'Maya starts behind Ben and walks straight past him to his other side. Ben stays still, facing the classroom door.',
    'Maya starts in front of Ben and walks straight past him to his other side. Ben stays still, facing the classroom door.',
    'Maya is in front of Ben.', 'Maya is behind Ben.',
    'Maya crosses Ben while his position and facing remain fixed.')
add('front_behind', 'park_reference_walk', 'park', 'reference_crosses', 'reference_person_facing',
    'Ana stays still. Leo starts with his back to her and walks straight backward past her without turning.',
    'Ana stays still. Leo starts facing her and walks straight past her without turning.',
    'Ana is in front of Leo.', 'Ana is behind Leo.',
    'Leo crosses Ana in both contexts without turning: backward motion puts her in front of him; forward motion puts her behind him.')
add('front_behind', 'home_door_approach', 'home', 'target_moves_without_crossing', 'reference_person_facing',
    'Maya stands in front of Ben. She walks straight toward him but stops before reaching him. Ben stays still, facing the front door.',
    'Maya stands behind Ben. She walks straight toward him but stops before reaching him. Ben stays still, facing the front door.',
    'Maya is in front of Ben.', 'Maya is behind Ben.',
    'Approaching without crossing preserves the initial relation to the fixed facing reference.')
add('front_behind', 'walking_together', 'walking', 'both_move', 'reference_person_facing',
    'Ana stands in front of Leo. Both walk north for the same distance. Leo faces north throughout.',
    'Ana stands behind Leo. Both walk north for the same distance. Leo faces north throughout.',
    'Ana is in front of Leo.', 'Ana is behind Leo.',
    'Equal translation and unchanged reference facing preserve the initial front/behind relation.')


def write_jsonl(path, rows):
    path.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows))


def main():
    OUT.mkdir(exist_ok=True)
    assert len(SCENES) == 35
    assert len({r['probe_id'] for r in SCENES}) == 35
    categories = Counter(r['category'] for r in SCENES)
    assert len(categories) == 7 and set(categories.values()) == {5}
    assert len({r[k] for r in SCENES for k in ('Context1', 'Context2')}) == 70
    for row in SCENES:
        assert all(row[k].strip() for k in ('Context1', 'Context2', 'Target1', 'Target2'))
        assert row['Target1'] != row['Target2']
        assert 'lower' not in (row['Context1'] + row['Context2']).lower()
        assert 'upper' not in (row['Context1'] + row['Context2']).lower()
        for field in ('Context1', 'Context2', 'Target1', 'Target2'):
            row[field + '_word_count'] = len(row[field].split())
    tf_rows = []
    for row in SCENES:
        for ci in (1, 2):
            for tj in (1, 2):
                context, statement = row[f'Context{ci}'], row[f'Target{tj}']
                label = 'True' if row[f'correct_target_for_context{ci}'] == f'Target{tj}' else 'False'
                tf_rows.append(dict(
                    example_id=f"{row['probe_id']}__C{ci}T{tj}",
                    source_probe_id=row['probe_id'], split_group_id=row['split_group_id'],
                    category=row['category'], setting=row['setting'], event_family=row['event_family'],
                    context_key=f'Context{ci}', target_key=f'Target{tj}',
                    context=context, statement=statement, label=label,
                    prompt=PROMPT.replace('{{Ci}}', context).replace('{{Tj}}', statement),
                    completion=' ' + label, split='unassigned', manual_review_status='pending',
                ))
    assert len(tf_rows) == 140
    assert Counter(r['label'] for r in tf_rows) == {'True': 70, 'False': 70}
    assert all(n == 4 for n in Counter(r['split_group_id'] for r in tf_rows).values())
    write_jsonl(OUT / 'probes.jsonl', SCENES)
    write_jsonl(OUT / 'true_false.jsonl', tf_rows)
    with (OUT / 'probes.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(SCENES[0]))
        writer.writeheader()
        writer.writerows(SCENES)
    (ROOT / 'true_false_prompt.txt').write_text(PROMPT)
    review = ['# Everyday spatial scenes: first batch', '',
              '35 matched pairs; five per relation; 140 derived True/False judgments.', '',
              'All pairs: C1 supports T1 and contradicts T2; C2 supports T2 and contradicts T1.',
              'Proposed data, not yet user-reviewed, assigned to a split, or evaluated.', '']
    current_category = None
    for i, row in enumerate(SCENES, 1):
        if row['category'] != current_category:
            current_category = row['category']
            review.extend([f'## {current_category.replace("_", " / ")}', ''])
        review.extend([
            f'### {i:02d}. {row["case_id"].replace("_", " ").capitalize()}', '',
            f'**ID:** `{row["probe_id"]}`  ',
            f'**Setting:** {row["setting"]} · **Family:** `{row["event_family"]}`', '',
            f'**C1:** {row["Context1"]}', '', f'**C2:** {row["Context2"]}', '',
            f'**T1:** {row["Target1"]}', '', f'**T2:** {row["Target2"]}', '',
            f'**Why:** {row["gold_rationale"]}', '',
        ])
    (OUT / 'review_examples.md').write_text('\n'.join(review))
    manifest = dict(
        probe_name='spatial_everyday_scenes', version=VERSION, paired_rows=35,
        contexts=70, target_completion_comparisons=70, true_false_judgments=140,
        by_category=dict(categories), by_setting=dict(Counter(r['setting'] for r in SCENES)),
        by_label=dict(Counter(r['label'] for r in tf_rows)),
        validation='Passed structural, uniqueness, count, label-balance, and grouping checks. These checks do not prove natural-language entailment.',
        manual_review_status='pending', evaluation_status='not_scored', split='unassigned',
        counting_note='35 curated scene pairs reuse event families; this is not 35 independent reasoning structures.',
        prompt_note='Matches statement_support_true_false.txt, including final newline; completions include one leading space.',
        hashes={name: hashlib.sha256((OUT / name).read_bytes()).hexdigest()
                for name in ('probes.jsonl', 'probes.csv', 'true_false.jsonl', 'review_examples.md')},
        generator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    (OUT / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps({k: manifest[k] for k in ('paired_rows', 'true_false_judgments', 'by_category', 'by_label')}, indent=2))


if __name__ == '__main__':
    main()
