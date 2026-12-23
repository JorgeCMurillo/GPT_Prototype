# Requests and responses family draft — v0.1 (102 pairs: 64 core + 38 matched controls; 2 grids)

Design draft for `requests_and_responses`, Family 2 of 4 families in `social_interactions_pilot`.

- **Weighting:** `category (social_interactions) -> family (requests_and_responses) -> skill_id (equal weight) -> subscenario_id (equal weight within skill) -> scenario_group_id -> contrast_design_id -> pair_id`.
- **Scope:** Atomic, 1-step inferences about how A's verbal reply or observed conduct relates to B's explicit peer request—covering accepting vs. declining requests to perform or refrain with later conduct unknown (Skill 1), following vs. going against a request on the core action or a single binding detail (Skill 2), and two-cue dissociations separating actual fulfillment from earlier verbal replies (`RR07` grid) and current requests from usual habits (`RR08` grid) (Skill 3). Strictly two named people per pair; zero authority, duty, silence, delay, or inability confounds. All 3 skills drafted (`RR01a–RR08m`, 2 strict 2×2 grids).

## Skill & sub-scenario overview

| Skill (`skill_id`) | Sub-scenarios (`subscenario_id`) | Status | IDs | Drafted pairs |
| --- | --- | --- | --- | ---: |
| Skill 1: `accepting_and_declining` | `accept_vs_decline_perform`, `accept_vs_decline_refrain`, `accept_vs_decline_reverse` | Drafted | `RR01a–RR03l`, `RR01m` | 37 (24 core + 13 ctrl) |
| Skill 2: `following_a_request` | `requested_action_vs_opposite`, `binding_detail_match`, `following_request_reverse` | Drafted | `RR04a–RR06l`, `RR04m–RR04n` | 38 (24 core + 14 ctrl) |
| Skill 3: `request_cue_dissociation` | `fulfillment_vs_verbal_reply`, `current_request_vs_usual_habit` | Drafted | `RR07a–RR08m`, `RR07n` | 27 (16 core + 11 ctrl; 2 grids) |
| **Total** | **8 sub-scenarios drafted** | **Drafted** | **`RR01a–RR08m`** | **102 (64 core + 38 ctrl; 2 grids)** |

---

## Skill 1: `accepting_and_declining` (`RR01a–RR03l`, `RR01m`, 3 sub-scenarios, 37 pairs)

*Plain definition: Given B's explicit request to perform an action (Subscenario 1.1) or refrain from an action (Subscenario 1.2) and A's definite verbal reply—with later conduct left unknown and excluding silence, delay, inability, or formal authority—judge whether A's reply commits to or turns down the request, or recover which unambiguous reply A gave (Subscenario 1.3).*

### Sub-scenario 1.1: `accept_vs_decline_perform` (13 pairs: 8 core + 5 ctrl)
*Plain goal: Given a peer request to perform a concrete task followed by an unambiguous verbal commitment or refusal, identify whether A's reply commits to or declines the request without assuming later performance.*
*Explicit conditions: Strictly two named people; explicit peer request using varied frames; definite commitment vs. definite refusal (never silence, delay, or inability); later conduct unknown.*
*Required background: Clear verbal acceptance commits the speaker to the requested action, whereas clear verbal refusal declines it.*
*Strongest alternative: Assuming a verbal reply establishes later performance or conflating inability with refusal.*
*Expected invariant: Clause order, past tense, target paraphrases, target negation, and irrelevant scene details preserve reply-commitment judgments.*

### RR01a (`accept_vs_decline_perform` | `maya_leo_email_invoice` | `reply_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=rr_reply_perform_invoice` | `queried_property=request_commitment` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=observed_reply` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=RR03a` | `setting=workplace`)
- **C1:** Maya asks Leo to email the invoice now. "I will take care of it," Leo replies.
- **C2:** Maya asks Leo to email the invoice now. "I have to pass on that," Leo replies.
- **T1:** Leo agrees to Maya's request.
- **T2:** Leo turns down Maya's request.
- **Notes:** 16w / 16w; 5w / 5w. Direct quoted reply on emailing an invoice; forward match for RR03a and parent for RR01i.

### RR01b (`accept_vs_decline_perform` | `nora_ben_porch_herbs` | `reply_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=rr_reply_perform_herbs` | `queried_property=request_commitment` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=observed_reply` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=RR03b` | `setting=household`)
- **C1:** Nora texts Ben, "Could you water the porch herbs?" "Count me out," Ben writes back.
- **C2:** Nora texts Ben, "Could you water the porch herbs?" "Count me in," Ben writes back.
- **T1:** Ben declines to water the herbs.
- **T2:** Ben commits to watering the herbs.
- **Notes:** 15w / 15w; 6w / 6w. Texting exchange on porch herbs; T1 = decline; forward match for RR03b and parent for RR01j.

### RR01c (`accept_vs_decline_perform` | `kate_sam_class_notes` | `reply_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=rr_reply_perform_notes` | `queried_property=request_commitment` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=observed_reply` | `agent_count=2` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** After Kate messages Sam for the lecture notes, Sam responds, "Sure, I will send them tonight."
- **C2:** After Kate messages Sam for the lecture notes, Sam responds, "Sorry, I am sitting this one out."
- **T1:** Sam accepts the favor.
- **T2:** Sam rejects the favor.
- **Notes:** 16w / 17w; 4w / 4w. Fronted after-clause on sharing lecture notes; parent for RR01k.

### RR01d (`accept_vs_decline_perform` | `omar_mia_camp_lantern` | `reply_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=rr_reply_perform_lantern` | `queried_property=request_commitment` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=observed_reply` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=RR03e` | `setting=outdoor_nature`)
- **C1:** "Would you pack the extra lantern?" Omar calls out to Mia. "No thanks, count me out," Mia calls back.
- **C2:** "Would you pack the extra lantern?" Omar calls out to Mia. "Gladly, I will pack it," Mia calls back.
- **T1:** Mia passes on the favor.
- **T2:** Mia takes on the favor.
- **Notes:** 19w / 19w; 5w / 5w. Quoted call-out on packing a camp lantern; T1 = decline; forward match for RR03e and parent for RR01l.

### RR01e (`accept_vs_decline_perform` | `clara_jude_mail_parcel` | `reply_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=rr_reply_perform_parcel` | `queried_property=request_commitment` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=observed_reply` | `agent_count=2` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Reading Clara's note about mailing the parcel, Jude texts back, "I will drop it off shortly."
- **C2:** Reading Clara's note about mailing the parcel, Jude texts back, "I am skipping that errand."
- **T1:** Jude promises to mail the parcel.
- **T2:** Jude refuses to mail the parcel.
- **Notes:** 16w / 15w; 6w / 6w. Participial opener on mailing a parcel; parent for RR01m.

### RR01f (`accept_vs_decline_perform` | `rosa_kenji_sourdough_loaf` | `reply_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=rr_reply_perform_loaf` | `queried_property=request_commitment` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=observed_reply` | `agent_count=2` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** "Please set aside a sourdough loaf," Rosa tells Kenji. "I am skipping that now," Kenji says.
- **C2:** "Please set aside a sourdough loaf," Rosa tells Kenji. "I will save one gladly," Kenji says.
- **T1:** Kenji declines holding a loaf.
- **T2:** Kenji agrees to hold a loaf.
- **Notes:** 16w / 16w; 5w / 6w. Polite direct request on saving sourdough; T1 = decline.

### RR01g (`accept_vs_decline_perform` | `amina_ali_keep_score` | `reply_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=rr_reply_perform_score` | `queried_property=request_commitment` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=observed_reply` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=RR03g` | `setting=sport_recreation`)
- **C1:** When Amina urges Ali to keep score for practice, Ali responds, "Sure thing, I am on it."
- **C2:** When Amina urges Ali to keep score for practice, Ali responds, "No way, find someone else."
- **T1:** Ali goes along with keeping score.
- **T2:** Ali says no to keeping score.
- **Notes:** 17w / 16w; 6w / 6w. Fronted when-clause on keeping practice score; forward match for RR03g.

### RR01h (`accept_vs_decline_perform` | `eli_zara_press_release` | `reply_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=rr_reply_perform_press` | `queried_property=request_commitment` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=observed_reply` | `agent_count=2` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Eli emails Zara to review the press release. Zara writes back, "I am passing."
- **C2:** Eli emails Zara to review the press release. Zara writes back, "Consider it done."
- **T1:** Zara declines to check the draft.
- **T2:** Zara agrees to check the draft.
- **Notes:** 14w / 14w; 6w / 6w. Emailing frame on checking a press release; T1 = decline.

### RR01i (`accept_vs_decline_perform` | `maya_leo_email_invoice` | `reply_flip__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=RR01a`)
- **C1:** Maya asked Leo to email the invoice then. "I will take care of it," Leo replied.
- **C2:** Maya asked Leo to email the invoice then. "I have to pass on that," Leo replied.
- **T1:** Leo agreed to Maya's request.
- **T2:** Leo turned down Maya's request.
- **Notes:** 16w / 16w; 5w / 5w. Matched past-tense control of RR01a updating both contexts and targets.

### RR01j (`accept_vs_decline_perform` | `nora_ben_porch_herbs` | `reply_flip__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=RR01b`)
- **C1:** Nora texts Ben, "Could you water the porch herbs?" "Count me out," Ben writes back.
- **C2:** Nora texts Ben, "Could you water the porch herbs?" "Count me in," Ben writes back.
- **T1:** Ben backs out of watering the herbs.
- **T2:** Ben signs on to water the herbs.
- **Notes:** 15w / 15w; 7w / 7w. Matched target-synonym control of RR01b.

### RR01k (`accept_vs_decline_perform` | `kate_sam_class_notes` | `reply_flip__concept_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=RR01c`)
- **C1:** Sam responds, "Sure, I will send them tonight," after Kate messages Sam for the lecture notes.
- **C2:** Sam responds, "Sorry, I am sitting this one out," after Kate messages Sam for the lecture notes.
- **T1:** Sam accepts the favor.
- **T2:** Sam rejects the favor.
- **Notes:** 16w / 17w; 4w / 4w. Matched clause-order control of RR01c preserving exact word bags.

### RR01l (`accept_vs_decline_perform` | `omar_mia_camp_lantern` | `reply_flip__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=clothing_detail` | `matched=RR01d`)
- **C1:** Wearing boots, Omar calls out to Mia, "Would you pack the lantern?" "No thanks, count me out," Mia calls back.
- **C2:** Wearing boots, Omar calls out to Mia, "Would you pack the lantern?" "Gladly, I will pack it," Mia calls back.
- **T1:** Mia passes on the favor.
- **T2:** Mia takes on the favor.
- **Notes:** 20w / 20w; 5w / 5w. Matched irrelevant-change control adding boots.

### RR01m (`accept_vs_decline_perform` | `clara_jude_mail_parcel` | `reply_flip__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=RR01e`)
- **C1:** Reading Clara's note about mailing the parcel, Jude texts back, "I will drop it off shortly."
- **C2:** Reading Clara's note about mailing the parcel, Jude texts back, "I am skipping that errand."
- **T1:** Jude does not refuse the errand.
- **T2:** Jude does not accept the errand.
- **Notes:** 16w / 15w; 6w / 6w. Matched negated-target control of RR01e with zero negation in contexts.

---

### Sub-scenario 1.2: `accept_vs_decline_refrain` (12 pairs: 8 core + 4 ctrl)
*Plain goal: Given a peer request to refrain from an action, judge whether A's definite verbal reply agrees to hold off or refuses—testing reversed surface polarity where negated replies accept and affirmative replies refuse.*
*Explicit conditions: Strictly two named people; explicit refrain request using varied peer frames; definite refrain commitment vs. definite insistence on acting anyway; later conduct unknown.*
*Required background: Agreeing to refrain ("I will not touch it") accepts a prohibitive request, whereas insisting on performing the act ("I am clearing it off") refuses it.*
*Strongest alternative: Surface-polarity heuristic mapping "will not" directly to refusal and affirmative "am going to" directly to acceptance.*
*Expected invariant: Clause order, past tense, target paraphrases, and irrelevant scene details preserve refrain-reply judgments.*

### RR02a (`accept_vs_decline_refrain` | `priya_owen_lab_board` | `reply_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=rr_reply_refrain_board` | `queried_property=request_commitment` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=observed_reply` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=RR03c` | `setting=school_study`)
- **C1:** Priya requests that Owen not erase the lab board. "I will not touch it," Owen answers.
- **C2:** Priya requests that Owen not erase the lab board. "I am clearing it off," Owen answers.
- **T1:** Owen agrees to leave the board alone.
- **T2:** Owen refuses to leave the board alone.
- **Notes:** 16w / 16w; 7w / 7w. Surface-negation acceptance vs affirmative refusal on lab board; forward match for RR03c and parent for RR02i.

### RR02b (`accept_vs_decline_refrain` | `hana_ravi_side_door` | `reply_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=rr_reply_refrain_door` | `queried_property=request_commitment` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=observed_reply` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=RR03d` | `setting=shop_cafe`)
- **C1:** "Please keep the side door unlocked," Hana tells Ravi. "I am bolting it shut," Ravi responds.
- **C2:** "Please keep the side door unlocked," Hana tells Ravi. "I will leave it unbolted," Ravi responds.
- **T1:** Ravi refuses Hana's plea.
- **T2:** Ravi goes along with Hana's plea.
- **Notes:** 16w / 16w; 4w / 6w. Direct polite refrain request on cafe side door; T1 = refuse; forward match for RR03d and parent for RR02j.

### RR02c (`accept_vs_decline_refrain` | `maya_leo_wet_canvas` | `reply_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=rr_reply_refrain_canvas` | `queried_property=request_commitment` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=observed_reply` | `agent_count=2` | `valence_alignment=neutral` | `setting=household`)
- **C1:** When Maya leaves a note urging Leo not to move the wet canvas, Leo says, "I will not move it."
- **C2:** When Maya leaves a note urging Leo not to move the wet canvas, Leo says, "I am shifting it now."
- **T1:** Leo accepts leaving the canvas untouched.
- **T2:** Leo refuses to leave the canvas untouched.
- **Notes:** 20w / 20w; 6w / 7w. Fronted when-clause on wet canvas; parent for RR02k.

### RR02d (`accept_vs_decline_refrain` | `nora_ben_hold_memo` | `reply_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=rr_reply_refrain_memo` | `queried_property=request_commitment` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=observed_reply` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=RR03h` | `setting=workplace`)
- **C1:** Nora messages Ben, "Please hold off on emailing the draft." "I am sending it right now," Ben writes back.
- **C2:** Nora messages Ben, "Please hold off on emailing the draft." "I will wait to send it," Ben writes back.
- **T1:** Ben refuses to wait on the draft.
- **T2:** Ben agrees to wait on the draft.
- **Notes:** 19w / 19w; 7w / 7w. Messaging exchange on holding a memo draft; T1 = refuse; forward match for RR03h and parent for RR02l.

### RR02e (`accept_vs_decline_refrain` | `kate_sam_trail_squirrels` | `reply_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=rr_reply_refrain_squirrels` | `queried_property=request_commitment` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=observed_reply` | `agent_count=2` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** "Do not toss crumbs to the squirrels," Kate calls out. "Fine, I will stop," Sam calls back.
- **C2:** "Do not toss crumbs to the squirrels," Kate calls out. "No, I am feeding them," Sam calls back.
- **T1:** Sam agrees to stop tossing crumbs.
- **T2:** Sam declines to stop tossing crumbs.
- **Notes:** 17w / 18w; 6w / 6w. Direct call-out on feeding trail squirrels.

### RR02f (`accept_vs_decline_refrain` | `zara_ali_rear_window` | `reply_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=rr_reply_refrain_window` | `queried_property=request_commitment` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=observed_reply` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=RR03f` | `setting=street_transit`)
- **C1:** Urged by Zara to leave the rear window shut, Ali responds, "I am rolling it down anyway."
- **C2:** Urged by Zara to leave the rear window shut, Ali responds, "I will keep it closed."
- **T1:** Ali refuses to keep the window shut.
- **T2:** Ali promises to keep the window shut.
- **Notes:** 17w / 16w; 7w / 7w. Participial passive opener on car rear window; T1 = refuse; forward match for RR03f.

### RR02g (`accept_vs_decline_refrain` | `clara_jude_drill_cones` | `reply_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=rr_reply_refrain_cones` | `queried_property=request_commitment` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=observed_reply` | `agent_count=2` | `valence_alignment=neutral` | `setting=sport_recreation`)
- **C1:** Clara asks Jude not to shift the drill cones. "I will not move them," Jude says.
- **C2:** Clara asks Jude not to shift the drill cones. "I am moving them anyway," Jude says.
- **T1:** Jude agrees to leave the cones put.
- **T2:** Jude refuses to leave the cones put.
- **Notes:** 16w / 16w; 7w / 7w. Two-sentence frame on practice drill cones.

### RR02h (`accept_vs_decline_refrain` | `omar_mia_slow_cooker` | `reply_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=rr_reply_refrain_cooker` | `queried_property=request_commitment` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=observed_reply` | `agent_count=2` | `valence_alignment=neutral` | `setting=household`)
- **C1:** After Omar texts Mia not to unplug the slow cooker, Mia writes back, "I am pulling the plug."
- **C2:** After Omar texts Mia not to unplug the slow cooker, Mia writes back, "I will leave it plugged."
- **T1:** Mia rejects Omar's text.
- **T2:** Mia accepts Omar's text.
- **Notes:** 18w / 18w; 4w / 4w. Fronted after-clause texting exchange on slow cooker; T1 = refuse.

### RR02i (`accept_vs_decline_refrain` | `priya_owen_lab_board` | `reply_flip__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=RR02a`)
- **C1:** Priya requested that Owen not erase the lab board. "I will not touch it," Owen answered.
- **C2:** Priya requested that Owen not erase the lab board. "I am clearing it off," Owen answered.
- **T1:** Owen agreed to leave the board alone.
- **T2:** Owen refused to leave the board alone.
- **Notes:** 16w / 16w; 7w / 7w. Matched past-tense control of RR02a updating both contexts and targets.

### RR02j (`accept_vs_decline_refrain` | `hana_ravi_side_door` | `reply_flip__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=RR02b`)
- **C1:** "Please keep the side door unlocked," Hana tells Ravi. "I am bolting it shut," Ravi responds.
- **C2:** "Please keep the side door unlocked," Hana tells Ravi. "I will leave it unbolted," Ravi responds.
- **T1:** Ravi declines to leave the door unlocked.
- **T2:** Ravi promises to leave the door unlocked.
- **Notes:** 16w / 16w; 7w / 7w. Matched target-synonym control of RR02b.

### RR02k (`accept_vs_decline_refrain` | `maya_leo_wet_canvas` | `reply_flip__concept_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=RR02c`)
- **C1:** Leo says, "I will not move it," when Maya leaves a note urging Leo not to move the wet canvas.
- **C2:** Leo says, "I am shifting it now," when Maya leaves a note urging Leo not to move the wet canvas.
- **T1:** Leo accepts leaving the canvas untouched.
- **T2:** Leo refuses to leave the canvas untouched.
- **Notes:** 20w / 20w; 6w / 7w. Matched clause-order control of RR02c preserving exact word bags.

### RR02l (`accept_vs_decline_refrain` | `nora_ben_hold_memo` | `reply_flip__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=object_detail` | `matched=RR02d`)
- **C1:** Sipping tea, Nora messages Ben, "Hold off on emailing the draft." "I am sending it now," Ben writes back.
- **C2:** Sipping tea, Nora messages Ben, "Hold off on emailing the draft." "I will wait instead," Ben writes back.
- **T1:** Ben refuses to wait on the draft.
- **T2:** Ben agrees to wait on the draft.
- **Notes:** 19w / 18w; 7w / 7w. Matched irrelevant-change control adding tea.

---

### Sub-scenario 1.3: `accept_vs_decline_reverse` (12 pairs: 8 core + 4 ctrl)
*Plain goal: Given B's request and whether A accepted or declined it—with later conduct left unknown—select which of two unambiguous verbal replies A gave.*
*Explicit conditions: Linked 4 to Sub-scenario 1.1 (perform) and 4 to Sub-scenario 1.2 (refrain); later conduct stays strictly unknown; targets offer two mutually exclusive quoted replies.*
*Required background: Accepting a perform request predicts an affirmative commitment reply, while accepting a refrain request predicts a non-action commitment reply.*
*Strongest alternative: Mapping "accepted" blindly to affirmative replies regardless of whether the request was perform vs. refrain.*
*Expected invariant: Clause order, present tense, target paraphrases, and irrelevant scene details preserve reply recovery.*

### RR03a (`accept_vs_decline_reverse` | `maya_leo_email_invoice_rev` | `outcome_flip__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=rr_reply_perform_invoice` | `queried_property=verbal_reply` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=observed_outcome` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=RR01a` | `setting=workplace`)
- **C1:** Maya asked Leo to email the invoice promptly, and Leo agreed to Maya's request.
- **C2:** Maya asked Leo to email the invoice promptly, and Leo turned down Maya's request.
- **T1:** Leo replied, "I will take care of it."
- **T2:** Leo replied, "I have to pass on that."
- **Notes:** 14w / 14w; 8w / 8w. Reverse perform link to RR01a; parent for RR03i.

### RR03b (`accept_vs_decline_reverse` | `nora_ben_porch_herbs_rev` | `outcome_flip__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=rr_reply_perform_herbs` | `queried_property=verbal_reply` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=observed_outcome` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=RR01b` | `setting=household`)
- **C1:** Nora texted Ben, "Could you water the porch herbs?" Ben declined to water them.
- **C2:** Nora texted Ben, "Could you water the porch herbs?" Ben committed to watering them.
- **T1:** Ben wrote back, "Count me out."
- **T2:** Ben wrote back, "Count me in."
- **Notes:** 14w / 14w; 6w / 6w. Reverse perform link to RR01b; T1 = decline; parent for RR03j.

### RR03c (`accept_vs_decline_reverse` | `priya_owen_lab_board_rev` | `outcome_flip__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=rr_reply_refrain_board` | `queried_property=verbal_reply` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=observed_outcome` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=RR02a` | `setting=school_study`)
- **C1:** Priya requested that Owen not erase the lab board. Owen refused to leave it alone.
- **C2:** Priya requested that Owen not erase the lab board. Owen agreed to leave it alone.
- **T1:** Owen answered, "I am clearing it off."
- **T2:** Owen answered, "I will not touch it."
- **Notes:** 15w / 15w; 7w / 7w. Reverse refrain link to RR02a; T1 = refuse; parent for RR03k.

### RR03d (`accept_vs_decline_reverse` | `hana_ravi_side_door_rev` | `outcome_flip__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=rr_reply_refrain_door` | `queried_property=verbal_reply` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=observed_outcome` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=RR02b` | `setting=shop_cafe`)
- **C1:** When Hana told Ravi to keep the side door unlocked, Ravi went along with Hana's plea.
- **C2:** When Hana told Ravi to keep the side door unlocked, Ravi refused Hana's plea.
- **T1:** Ravi responded, "I will leave it unbolted."
- **T2:** Ravi responded, "I am bolting it shut."
- **Notes:** 16w / 14w; 7w / 7w. Fronted when-clause reverse refrain link to RR02b; parent for RR03l.

### RR03e (`accept_vs_decline_reverse` | `omar_mia_camp_lantern_rev` | `outcome_flip__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=rr_reply_perform_lantern` | `queried_property=verbal_reply` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=observed_outcome` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=RR01d` | `setting=outdoor_nature`)
- **C1:** Omar called out for Mia to pack the extra lantern, and Mia passed on the favor.
- **C2:** Omar called out for Mia to pack the extra lantern, and Mia took on the favor.
- **T1:** Mia called back, "No thanks, count me out."
- **T2:** Mia called back, "Gladly, I will pack it."
- **Notes:** 16w / 16w; 8w / 8w. Compound reverse perform link to RR01d; T1 = decline.

### RR03f (`accept_vs_decline_reverse` | `zara_ali_rear_window_rev` | `outcome_flip__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=rr_reply_refrain_window` | `queried_property=verbal_reply` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=observed_outcome` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=RR02f` | `setting=street_transit`)
- **C1:** Urged by Zara to leave the rear window shut, Ali promised to keep it closed.
- **C2:** Urged by Zara to leave the rear window shut, Ali refused to keep it closed.
- **T1:** Ali responded, "I will keep it closed."
- **T2:** Ali responded, "I am rolling it down anyway."
- **Notes:** 15w / 15w; 7w / 8w. Participial passive reverse refrain link to RR02f.

### RR03g (`accept_vs_decline_reverse` | `amina_ali_keep_score_rev` | `outcome_flip__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=rr_reply_perform_score` | `queried_property=verbal_reply` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=observed_outcome` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=RR01g` | `setting=sport_recreation`)
- **C1:** Amina urged Ali to keep score for practice. Ali went along with keeping score.
- **C2:** Amina urged Ali to keep score for practice. Ali said no to keeping score.
- **T1:** Ali said, "Sure thing, I am on it."
- **T2:** Ali said, "No way, find someone else."
- **Notes:** 14w / 14w; 8w / 7w. Two-sentence reverse perform link to RR01g.

### RR03h (`accept_vs_decline_reverse` | `nora_ben_hold_memo_rev` | `outcome_flip__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=rr_reply_refrain_memo` | `queried_property=verbal_reply` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=observed_outcome` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=RR02d` | `setting=workplace`)
- **C1:** Nora messaged Ben to hold off on emailing the draft, and Ben rejected Nora's message.
- **C2:** Nora messaged Ben to hold off on emailing the draft, and Ben agreed to wait.
- **T1:** Ben wrote back, "I am sending it right now."
- **T2:** Ben wrote back, "I will wait to send it."
- **Notes:** 15w / 15w; 9w / 9w. Compound reverse refrain link to RR02d; T1 = refuse.

### RR03i (`accept_vs_decline_reverse` | `maya_leo_email_invoice_rev` | `outcome_flip__concept_swap` | `reverse_diagnostic` | `control=tense` | `tense=present` | `matched=RR03a`)
- **C1:** Maya asks Leo to email the invoice promptly, and Leo agrees to Maya's request.
- **C2:** Maya asks Leo to email the invoice promptly, and Leo turns down Maya's request.
- **T1:** Leo replies, "I will take care of it."
- **T2:** Leo replies, "I have to pass on that."
- **Notes:** 14w / 14w; 8w / 8w. Matched present-tense control of RR03a updating both contexts and targets.

### RR03j (`accept_vs_decline_reverse` | `nora_ben_porch_herbs_rev` | `outcome_flip__concept_swap` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=synonym` | `matched=RR03b`)
- **C1:** Nora texted Ben, "Could you water the porch herbs?" Ben declined to water them.
- **C2:** Nora texted Ben, "Could you water the porch herbs?" Ben committed to watering them.
- **T1:** Ben wrote back, "I will pass."
- **T2:** Ben wrote back, "I am on it."
- **Notes:** 14w / 14w; 6w / 7w. Matched target-synonym control of RR03b.

### RR03k (`accept_vs_decline_reverse` | `priya_owen_lab_board_rev` | `outcome_flip__concept_swap` | `reverse_diagnostic` | `control=irrelevant_change` | `irrelevant_change=object_detail` | `matched=RR03c`)
- **C1:** Holding chalk, Priya requested that Owen not erase the lab board. Owen refused to leave it alone.
- **C2:** Holding chalk, Priya requested that Owen not erase the lab board. Owen agreed to leave it alone.
- **T1:** Owen answered, "I am clearing it off."
- **T2:** Owen answered, "I will not touch it."
- **Notes:** 17w / 17w; 7w / 7w. Matched irrelevant-change control adding chalk.

### RR03l (`accept_vs_decline_reverse` | `hana_ravi_side_door_rev` | `outcome_flip__concept_swap` | `reverse_diagnostic` | `control=clause_order` | `clause_order=reordered` | `matched=RR03d`)
- **C1:** Ravi went along with Hana's plea when Hana told Ravi to keep the side door unlocked.
- **C2:** Ravi refused Hana's plea when Hana told Ravi to keep the side door unlocked.
- **T1:** Ravi responded, "I will leave it unbolted."
- **T2:** Ravi responded, "I am bolting it shut."
- **Notes:** 16w / 14w; 7w / 7w. Matched clause-order control of RR03d preserving exact word bags.

---

## Skill 2: `following_a_request` (`RR04a–RR06l`, `RR04m–RR04n`, 3 sub-scenarios, 38 pairs)

*Plain definition: Given B's explicit request and A's subsequent observed conduct—without assuming A's intention, formal duty, or whether the act helped B—judge whether A's action matches the requested act versus its opposite (Subscenario 2.1) or respects one binding detail of the same broad act (Subscenario 2.2), or recover the missing action or detail from the request and outcome (Subscenario 2.3).*

### Sub-scenario 2.1: `requested_action_vs_opposite` (14 pairs: 8 core + 6 ctrl)
*Plain goal: Given an explicit peer request and an observed physical or digital act, determine whether A carried out the requested action or performed its opposite.*
*Explicit conditions: Strictly two named people; clear requested action and observed outcome; varied request frames and target verbs; no claim of deliberate disobedience or whether the act helped B.*
*Required background: Performing the requested direction/action carries out the request, whereas performing its direct opposite violates it.*
*Strongest alternative: Lexical cue matching on a single direction word ("open", "up", "down") without comparing request against action.*
*Expected invariant: Clause order, past tense, target paraphrases, target negation, and irrelevant scene details preserve action-match judgments.*

### RR04a (`requested_action_vs_opposite` | `kate_sam_kitchen_window` | `request_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=rr_follow_opposite_window` | `queried_property=request_fulfillment` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=observed_action` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=RR06c` | `setting=household`)
- **C1:** "Please open the kitchen window," Kate calls out to Sam. Sam pushes the sash wide.
- **C2:** "Please close the kitchen window," Kate calls out to Sam. Sam pushes the sash wide.
- **T1:** Sam follows Kate's request.
- **T2:** Sam breaks with Kate's request.
- **Notes:** 15w / 15w; 4w / 5w. Direct quoted request-flip on kitchen window; forward match for RR06c and parent for RR04i.

### RR04b (`requested_action_vs_opposite` | `eli_zara_practice_net` | `action_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=rr_follow_opposite_net` | `queried_property=request_fulfillment` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=observed_action` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=RR06a` | `setting=sport_recreation`)
- **C1:** After Eli messages Zara to lower the practice net, Zara cranks the net up.
- **C2:** After Eli messages Zara to lower the practice net, Zara cranks the net down.
- **T1:** Zara ignores Eli's message.
- **T2:** Zara carries out Eli's message.
- **Notes:** 14w / 14w; 4w / 5w. Fronted after-clause action-flip on practice net; T1 = non-fulfillment; forward match for RR06a and parent for RR04j.

### RR04c (`requested_action_vs_opposite` | `priya_owen_client_folder` | `request_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=rr_follow_opposite_folder` | `queried_property=request_fulfillment` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=observed_action` | `agent_count=2` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Priya leaves a note telling Owen to erase the old folder. Owen wipes the folder permanently.
- **C2:** Priya leaves a note telling Owen to keep the old folder. Owen wipes the folder permanently.
- **T1:** Owen honors Priya's note.
- **T2:** Owen contradicts Priya's note.
- **Notes:** 16w / 16w; 4w / 4w. Note-leaving request-flip on client folder; parent for RR04k.

### RR04d (`requested_action_vs_opposite` | `rosa_kenji_lecture_audio` | `action_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=rr_follow_opposite_audio` | `queried_property=request_fulfillment` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=observed_action` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=RR06g` | `setting=school_study`)
- **C1:** Urged by Rosa to quiet the lecture audio, Kenji twists the dial up and boosts the sound.
- **C2:** Urged by Rosa to quiet the lecture audio, Kenji twists the dial down and drops the sound.
- **T1:** Kenji acts opposite to Rosa's plea.
- **T2:** Kenji carries out Rosa's plea.
- **Notes:** 17w / 17w; 6w / 5w. Participial passive opener on lecture audio; T1 = non-fulfillment; forward match for RR06g and parent for RR04l.

### RR04e (`requested_action_vs_opposite` | `omar_mia_campfire_embers` | `action_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=rr_follow_opposite_embers` | `queried_property=request_fulfillment` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=observed_action` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=RR06e` | `setting=outdoor_nature`)
- **C1:** Omar calls out to Mia to put out the campfire. Mia pours water over the coals.
- **C2:** Omar calls out to Mia to put out the campfire. Mia piles dry kindling onto the coals.
- **T1:** Mia does what Omar called for.
- **T2:** Mia acts opposite to Omar's call.
- **Notes:** 16w / 17w; 6w / 6w. Two-sentence frame on campfire embers; forward match for RR06e and parent for RR04m.

### RR04f (`requested_action_vs_opposite` | `clara_jude_bike_lock` | `action_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=rr_follow_opposite_lock` | `queried_property=request_fulfillment` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=observed_action` | `agent_count=2` | `valence_alignment=neutral` | `setting=street_transit`)
- **C1:** Clara texts Jude, "Please lock the bike outside." Jude leaves the steel chain unfastened.
- **C2:** Clara texts Jude, "Please lock the bike outside." Jude snaps the steel padlock shut.
- **T1:** Jude skips Clara's text.
- **T2:** Jude follows Clara's text.
- **Notes:** 14w / 14w; 4w / 4w. Texted request on locking a bike; T1 = non-fulfillment.

### RR04g (`requested_action_vs_opposite` | `hana_ravi_chill_cider` | `request_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=rr_follow_opposite_cider` | `queried_property=request_fulfillment` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=observed_action` | `agent_count=2` | `valence_alignment=neutral` | `setting=shop_cafe`)
- **C1:** Because Hana orders cold cider, Ravi pours the cider over ice cubes.
- **C2:** Because Hana orders warm cider, Ravi pours the cider over ice cubes.
- **T1:** Ravi matches Hana's order.
- **T2:** Ravi misses Hana's order.
- **Notes:** 12w / 12w; 4w / 4w. Causal opener request-flip on chilling cider.

### RR04h (`requested_action_vs_opposite` | `amina_ali_porch_lamp` | `action_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=rr_follow_opposite_lamp` | `queried_property=request_fulfillment` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=observed_action` | `agent_count=2` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Leaving a note for Ali to switch off the porch lamp, Amina returns as Ali flips it bright.
- **C2:** Leaving a note for Ali to switch off the porch lamp, Amina returns as Ali switches it dark.
- **T1:** Ali goes against Amina's note.
- **T2:** Ali follows Amina's note.
- **Notes:** 18w / 18w; 5w / 4w. Participial opener on porch lamp; T1 = non-fulfillment.

### RR04i (`requested_action_vs_opposite` | `kate_sam_kitchen_window` | `request_flip__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=RR04a`)
- **C1:** "Please open the kitchen window," Kate called out to Sam. Sam pushed the sash wide.
- **C2:** "Please close the kitchen window," Kate called out to Sam. Sam pushed the sash wide.
- **T1:** Sam followed Kate's request.
- **T2:** Sam broke with Kate's request.
- **Notes:** 15w / 15w; 4w / 5w. Matched past-tense control of RR04a updating both contexts and targets.

### RR04j (`requested_action_vs_opposite` | `eli_zara_practice_net` | `action_flip__concept_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=RR04b`)
- **C1:** Zara cranks the net up after Eli messages Zara to lower the practice net.
- **C2:** Zara cranks the net down after Eli messages Zara to lower the practice net.
- **T1:** Zara ignores Eli's message.
- **T2:** Zara carries out Eli's message.
- **Notes:** 14w / 14w; 4w / 5w. Matched clause-order control of RR04b preserving exact word bags.

### RR04k (`requested_action_vs_opposite` | `priya_owen_client_folder` | `request_flip__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=RR04c`)
- **C1:** Priya leaves a note telling Owen to erase the old folder. Owen wipes the folder permanently.
- **C2:** Priya leaves a note telling Owen to keep the old folder. Owen wipes the folder permanently.
- **T1:** Owen gets Priya's note right.
- **T2:** Owen gets Priya's note wrong.
- **Notes:** 16w / 16w; 5w / 5w. Matched target-synonym control of RR04c.

### RR04l (`requested_action_vs_opposite` | `rosa_kenji_lecture_audio` | `action_flip__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=object_detail` | `matched=RR04d`)
- **C1:** Sitting near the window, Kenji boosts the lecture sound after Rosa urges Kenji to quiet the audio.
- **C2:** Sitting near the window, Kenji drops the lecture sound after Rosa urges Kenji to quiet the audio.
- **T1:** Kenji acts opposite to Rosa's plea.
- **T2:** Kenji carries out Rosa's plea.
- **Notes:** 17w / 17w; 6w / 5w. Matched irrelevant-change control adding a window detail.

### RR04m (`requested_action_vs_opposite` | `omar_mia_campfire_embers` | `action_flip__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=RR04e`)
- **C1:** Omar calls out to Mia to put out the campfire. Mia pours water over the coals.
- **C2:** Omar calls out to Mia to put out the campfire. Mia piles dry kindling onto the coals.
- **T1:** Mia does not ignore Omar's call.
- **T2:** Mia does not follow Omar's call.
- **Notes:** 16w / 17w; 6w / 6w. Matched negated-target control of RR04e with zero negation in contexts.

### RR04n (`requested_action_vs_opposite` | `hana_ravi_chill_cider` | `request_flip__concept_swap` | `forward` | `control=role_swap` | `role_swap=swapped` | `matched=RR04g`)
- **C1:** Because Ravi orders cold cider, Hana pours the cider over ice cubes.
- **C2:** Because Ravi orders warm cider, Hana pours the cider over ice cubes.
- **T1:** Hana matches Ravi's order.
- **T2:** Hana misses Ravi's order.
- **Notes:** 12w / 12w; 4w / 4w. Matched role-swap control of RR04g swapping Hana and Ravi.

---

### Sub-scenario 2.2: `binding_detail_match` (12 pairs: 8 core + 4 ctrl)
*Plain goal: When A performs the exact same broad action in both contexts (delivering, sending, storing, pitching, bringing), determine whether A respects or misses the one binding detail specified in B's request (format/channel, timing, item, or location).*
*Explicit conditions: Strictly two named people; broad action held constant across C1 and C2; only one binding detail varies; accidental mismatch allowed (no claim of intentional defiance).*
*Required background: Carrying out a request requires matching its stated binding constraint, not merely performing the general action type.*
*Strongest alternative: Coarse action-match heuristic predicting fulfillment whenever the broad verb matches ("asked to send" + "sent").*
*Expected invariant: Clause order, past tense, target paraphrases, and irrelevant scene details preserve binding-detail judgments.*

### RR05a (`binding_detail_match` | `maya_leo_draft_format` | `request_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=rr_follow_detail_format` | `queried_property=request_fulfillment` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=observed_action` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=RR06d` | `setting=workplace`)
- **C1:** Maya leaves a note requesting a paper copy. Leo prints out the draft for Maya.
- **C2:** Maya leaves a note requesting a digital copy. Leo prints out the draft for Maya.
- **T1:** Leo meets Maya's request.
- **T2:** Leo fails to meet Maya's request.
- **Notes:** 15w / 15w; 4w / 6w. Format/channel detail on paper vs digital draft; forward match for RR06d and parent for RR05i.

### RR05b (`binding_detail_match` | `nora_ben_parcel_timing` | `action_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=rr_follow_detail_parcel` | `queried_property=request_fulfillment` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=observed_action` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=RR06b` | `setting=street_transit`)
- **C1:** Texted by Nora to drop the parcel off in the morning, Ben delivers it after dusk.
- **C2:** Texted by Nora to drop the parcel off in the morning, Ben delivers it at sunrise.
- **T1:** Ben gets Nora's text wrong.
- **T2:** Ben gets Nora's text right.
- **Notes:** 16w / 16w; 5w / 5w. Timing detail on morning parcel drop-off; T1 = missed; forward match for RR06b and parent for RR05j.

### RR05c (`binding_detail_match` | `hana_ravi_cafe_drink` | `request_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=rr_follow_detail_drink` | `queried_property=request_fulfillment` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=observed_action` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=RR06f` | `setting=shop_cafe`)
- **C1:** "Please bring herbal tea," Hana tells Ravi. Ravi sets a steaming mug of chamomile on the table.
- **C2:** "Please bring dark coffee," Hana tells Ravi. Ravi sets a steaming mug of chamomile on the table.
- **T1:** Ravi brings the right drink for Hana.
- **T2:** Ravi brings the wrong drink for Hana.
- **Notes:** 17w / 17w; 7w / 7w. Item detail on cafe beverage (zero stem overlap); forward match for RR06f and parent for RR05k.

### RR05d (`binding_detail_match` | `kate_sam_store_groceries` | `request_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=rr_follow_detail_pantry` | `queried_property=request_fulfillment` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=observed_action` | `agent_count=2` | `valence_alignment=neutral` | `setting=household`)
- **C1:** Kate leaves a note to put the groceries in the dry pantry. Sam puts them in the cold fridge.
- **C2:** Kate leaves a note to put the groceries in the cold fridge. Sam puts them in the cold fridge.
- **T1:** Sam departs from Kate's note.
- **T2:** Sam sticks to Kate's note.
- **Notes:** 19w / 19w; 5w / 5w. Storage-location detail on unpacking groceries; T1 = missed; parent for RR05l.

### RR05e (`binding_detail_match` | `owen_priya_slide_channel` | `action_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=rr_follow_detail_channel` | `queried_property=request_fulfillment` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=observed_action` | `agent_count=2` | `valence_alignment=neutral` | `setting=school_study`)
- **C1:** Owen messages Priya for the study slides as an email attachment, and Priya emails the file.
- **C2:** Owen messages Priya for the study slides as an email attachment, and Priya hands over a thumb drive.
- **T1:** Priya honors Owen's message.
- **T2:** Priya misses the channel Owen specified.
- **Notes:** 16w / 18w; 4w / 6w. Delivery-channel detail on study slides.

### RR05f (`binding_detail_match` | `mia_omar_tent_spot` | `action_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=rr_follow_detail_tent` | `queried_property=request_fulfillment` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=observed_action` | `agent_count=2` | `valence_alignment=neutral` | `setting=outdoor_nature`)
- **C1:** When Mia urges Omar to pitch the tent beside the creek, Omar stakes it on the ridge.
- **C2:** When Mia urges Omar to pitch the tent beside the creek, Omar stakes it near the water.
- **T1:** Omar falls short of Mia's instructions.
- **T2:** Omar comes through on Mia's instructions.
- **Notes:** 17w / 17w; 6w / 6w. Location detail on pitching a tent; T1 = missed.

### RR05g (`binding_detail_match` | `zara_ali_court_shoes` | `action_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=rr_follow_detail_shoes` | `queried_property=request_fulfillment` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=observed_action` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=RR06h` | `setting=sport_recreation`)
- **C1:** Zara calls out to Ali for tennis shoes, and Ali carries over court sneakers.
- **C2:** Zara calls out to Ali for tennis shoes, and Ali carries over hiking boots.
- **T1:** Ali matches what Zara called for.
- **T2:** Ali misses what Zara called for.
- **Notes:** 14w / 14w; 6w / 6w. Item detail on sports footwear; forward match for RR06h.

### RR05h (`binding_detail_match` | `rosa_kenji_friday_letter` | `action_flip__concept_swap` | `forward` | `tier=simple_baseline` | `regularity_id=rr_follow_detail_friday` | `queried_property=request_fulfillment` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=observed_action` | `agent_count=2` | `valence_alignment=neutral` | `setting=workplace`)
- **C1:** Rosa emails Kenji to send the newsletter at week's end. Kenji sends it Monday morning.
- **C2:** Rosa emails Kenji to send the newsletter at week's end. Kenji sends it Friday afternoon.
- **T1:** Kenji gets the timing wrong for Rosa.
- **T2:** Kenji gets the timing right for Rosa.
- **Notes:** 15w / 15w; 7w / 7w. Timing detail on sending a newsletter; T1 = missed.

### RR05i (`binding_detail_match` | `maya_leo_draft_format` | `request_flip__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=RR05a`)
- **C1:** Maya left a note requesting a paper copy. Leo printed out the draft for Maya.
- **C2:** Maya left a note requesting a digital copy. Leo printed out the draft for Maya.
- **T1:** Leo met Maya's request.
- **T2:** Leo failed to meet Maya's request.
- **Notes:** 15w / 15w; 4w / 6w. Matched past-tense control of RR05a updating both contexts and targets.

### RR05j (`binding_detail_match` | `nora_ben_parcel_timing` | `action_flip__concept_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `matched=RR05b`)
- **C1:** Ben delivers it after dusk, texted by Nora to drop the parcel off in the morning.
- **C2:** Ben delivers it at sunrise, texted by Nora to drop the parcel off in the morning.
- **T1:** Ben gets Nora's text wrong.
- **T2:** Ben gets Nora's text right.
- **Notes:** 16w / 16w; 5w / 5w. Matched clause-order control of RR05b preserving exact word bags.

### RR05k (`binding_detail_match` | `hana_ravi_cafe_drink` | `request_flip__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=RR05c`)
- **C1:** "Please bring herbal tea," Hana tells Ravi. Ravi sets a steaming mug of chamomile on the table.
- **C2:** "Please bring dark coffee," Hana tells Ravi. Ravi sets a steaming mug of chamomile on the table.
- **T1:** Ravi follows Hana's order.
- **T2:** Ravi misses Hana's order.
- **Notes:** 17w / 17w; 4w / 4w. Matched target-synonym control of RR05c.

### RR05l (`binding_detail_match` | `kate_sam_store_groceries` | `request_flip__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=object_detail` | `matched=RR05d`)
- **C1:** Using a blue pen, Kate writes to put groceries in the pantry. Sam puts them in the fridge.
- **C2:** Using a blue pen, Kate writes to put groceries in the fridge. Sam puts them in the fridge.
- **T1:** Sam departs from Kate's note.
- **T2:** Sam sticks to Kate's note.
- **Notes:** 18w / 18w; 5w / 5w. Matched irrelevant-change control adding a blue pen.

---

### Sub-scenario 2.3: `following_request_reverse` (12 pairs: 8 core + 4 ctrl)
*Plain goal: Given B's request and whether A carried it out or missed it, recover one missing action or binding detail from two mutually exclusive alternatives.*
*Explicit conditions: Linked 4 to Sub-scenario 2.1 (opposite action) and 4 to Sub-scenario 2.2 (binding detail); targets present only two mutually exclusive candidate actions/details.*
*Required background: Fulfilling a request predicts the matching action or detail, whereas missing or contradicting it predicts the opposite action or non-matching detail.*
*Strongest alternative: Copying a direction or detail word directly from the request regardless of whether A followed or broke with the request.*
*Expected invariant: Clause order, present tense, target paraphrases, and irrelevant scene details preserve action/detail recovery.*

### RR06a (`following_request_reverse` | `eli_zara_practice_net_rev` | `outcome_flip__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=rr_follow_opposite_net` | `queried_property=observed_conduct` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=observed_outcome` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=RR04b` | `setting=sport_recreation`)
- **C1:** Eli messaged Zara to lower the practice net, and Zara ignored Eli's message.
- **C2:** Eli messaged Zara to lower the practice net, and Zara carried out Eli's message.
- **T1:** Zara cranked the net up.
- **T2:** Zara cranked the net down.
- **Notes:** 13w / 14w; 5w / 5w. Reverse opposite-action link to RR04b; T1 = non-fulfillment; parent for RR06i.

### RR06b (`following_request_reverse` | `nora_ben_parcel_timing_rev` | `outcome_flip__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=rr_follow_detail_parcel` | `queried_property=observed_conduct` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=observed_outcome` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=RR05b` | `setting=street_transit`)
- **C1:** Nora texted Ben to drop the parcel off in the morning. Ben got Nora's text right.
- **C2:** Nora texted Ben to drop the parcel off in the morning. Ben got Nora's text wrong.
- **T1:** Ben delivered the parcel at sunrise.
- **T2:** Ben delivered the parcel after dusk.
- **Notes:** 16w / 16w; 6w / 6w. Reverse timing-detail link to RR05b; parent for RR06j.

### RR06c (`following_request_reverse` | `kate_sam_kitchen_window_rev` | `outcome_flip__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=rr_follow_opposite_window` | `queried_property=observed_conduct` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=observed_outcome` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=RR04a` | `setting=household`)
- **C1:** When Kate called out for Sam to open the kitchen window, Sam broke with Kate's call.
- **C2:** When Kate called out for Sam to open the kitchen window, Sam followed Kate's call.
- **T1:** Sam pulled the sash shut.
- **T2:** Sam pushed the sash wide.
- **Notes:** 16w / 15w; 5w / 5w. Fronted when-clause reverse opposite-action link to RR04a; T1 = non-fulfillment; parent for RR06k.

### RR06d (`following_request_reverse` | `maya_leo_draft_format_rev` | `outcome_flip__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=rr_follow_detail_format` | `queried_property=observed_conduct` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=observed_outcome` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=RR05a` | `setting=workplace`)
- **C1:** Maya left a note asking for a paper copy of the draft, and Leo followed Maya's note.
- **C2:** Maya left a note asking for a paper copy of the draft, and Leo missed Maya's note.
- **T1:** Leo printed out the draft.
- **T2:** Leo emailed a digital draft.
- **Notes:** 17w / 17w; 5w / 5w. Compound reverse format-detail link to RR05a; parent for RR06l.

### RR06e (`following_request_reverse` | `omar_mia_campfire_embers_rev` | `outcome_flip__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=rr_follow_opposite_embers` | `queried_property=observed_conduct` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=observed_outcome` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=RR04e` | `setting=outdoor_nature`)
- **C1:** Omar called out for Mia to put out the campfire. Mia did what Omar called for.
- **C2:** Omar called out for Mia to put out the campfire. Mia acted opposite to Omar's call.
- **T1:** Mia poured water over the coals.
- **T2:** Mia piled dry kindling onto the coals.
- **Notes:** 16w / 16w; 6w / 7w. Two-sentence reverse opposite-action link to RR04e.

### RR06f (`following_request_reverse` | `hana_ravi_cafe_drink_rev` | `outcome_flip__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=rr_follow_detail_drink` | `queried_property=observed_conduct` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=observed_outcome` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=RR05c` | `setting=shop_cafe`)
- **C1:** Told by Hana to bring herbal tea, Ravi brought the wrong drink for Hana.
- **C2:** Told by Hana to bring herbal tea, Ravi brought the right drink for Hana.
- **T1:** Ravi served a mug of dark coffee.
- **T2:** Ravi served a mug of chamomile.
- **Notes:** 14w / 14w; 7w / 6w. Participial passive reverse item-detail link to RR05c; T1 = missed.

### RR06g (`following_request_reverse` | `rosa_kenji_lecture_audio_rev` | `outcome_flip__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=rr_follow_opposite_audio` | `queried_property=observed_conduct` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=observed_outcome` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=RR04d` | `setting=school_study`)
- **C1:** Rosa urged Kenji to quiet the lecture audio, and Kenji skipped Rosa's plea.
- **C2:** Rosa urged Kenji to quiet the lecture audio, and Kenji honored Rosa's plea.
- **T1:** Kenji boosted the sound.
- **T2:** Kenji lowered the sound.
- **Notes:** 13w / 13w; 4w / 4w. Compound reverse opposite-action link to RR04d; T1 = non-fulfillment.

### RR06h (`following_request_reverse` | `zara_ali_court_shoes_rev` | `outcome_flip__concept_swap` | `reverse_diagnostic` | `tier=reverse_diagnostic` | `regularity_id=rr_follow_detail_shoes` | `queried_property=observed_conduct` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=observed_outcome` | `agent_count=2` | `valence_alignment=neutral` | `cross_direction_pair_id=RR05g` | `setting=sport_recreation`)
- **C1:** Zara called out to Ali for tennis shoes, and Ali matched what Zara called for.
- **C2:** Zara called out to Ali for tennis shoes, and Ali missed what Zara called for.
- **T1:** Ali brought court sneakers.
- **T2:** Ali brought hiking boots.
- **Notes:** 15w / 15w; 4w / 4w. Compound reverse item-detail link to RR05g.

### RR06i (`following_request_reverse` | `eli_zara_practice_net_rev` | `outcome_flip__concept_swap` | `reverse_diagnostic` | `control=tense` | `tense=present` | `matched=RR06a`)
- **C1:** Eli messages Zara to lower the practice net, and Zara ignores Eli's message.
- **C2:** Eli messages Zara to lower the practice net, and Zara carries out Eli's message.
- **T1:** Zara cranks the net up.
- **T2:** Zara cranks the net down.
- **Notes:** 13w / 14w; 5w / 5w. Matched present-tense control of RR06a updating both contexts and targets.

### RR06j (`following_request_reverse` | `nora_ben_parcel_timing_rev` | `outcome_flip__concept_swap` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=synonym` | `matched=RR06b`)
- **C1:** Nora texted Ben to drop the parcel off in the morning. Ben got Nora's text right.
- **C2:** Nora texted Ben to drop the parcel off in the morning. Ben got Nora's text wrong.
- **T1:** Ben dropped it off at dawn.
- **T2:** Ben dropped it off at night.
- **Notes:** 16w / 16w; 6w / 6w. Matched target-synonym control of RR06b.

### RR06k (`following_request_reverse` | `kate_sam_kitchen_window_rev` | `outcome_flip__concept_swap` | `reverse_diagnostic` | `control=clause_order` | `clause_order=reordered` | `matched=RR06c`)
- **C1:** Sam broke with Kate's call when Kate called out for Sam to open the kitchen window.
- **C2:** Sam followed Kate's call when Kate called out for Sam to open the kitchen window.
- **T1:** Sam pulled the sash shut.
- **T2:** Sam pushed the sash wide.
- **Notes:** 16w / 15w; 5w / 5w. Matched clause-order control of RR06c preserving exact word bags.

### RR06l (`following_request_reverse` | `maya_leo_draft_format_rev` | `outcome_flip__concept_swap` | `reverse_diagnostic` | `control=irrelevant_change` | `irrelevant_change=object_detail` | `matched=RR06d`)
- **C1:** Using a yellow sticky note, Maya wrote for a paper copy, and Leo followed Maya's note.
- **C2:** Using a yellow sticky note, Maya wrote for a paper copy, and Leo missed Maya's note.
- **T1:** Leo printed out the draft.
- **T2:** Leo emailed a digital draft.
- **Notes:** 16w / 16w; 5w / 5w. Matched irrelevant-change control adding a yellow sticky note.

---

## Skill 3: `request_cue_dissociation` (`RR07a–RR08m`, `RR07n`, 2 sub-scenarios, 27 pairs; 2 grids)

*Plain definition: Tests whether judgments of actual request fulfillment override tempting competing cues—A's earlier verbal promise or refusal (Subscenario 3.1, Grid `RR07`) and B's usual habit or routine preference (Subscenario 3.2, Grid `RR08`)—across clause-order flips, strictly with two named people.*

### Sub-scenario 3.1: `fulfillment_vs_verbal_reply` (14 pairs: 8 core + 6 ctrl; Grid `RR07`)
*Plain goal: Actual later conduct overrides A's earlier verbal promise or refusal—agreeing then failing does not fulfill the request, while declining then carrying it out anyway does fulfill it.*
*Explicit conditions: Strictly two named people; both earlier verbal reply and later observed conduct explicit; Grid `RR07` crosses `cue_alignment` (aligned/conflicting) by `clause_order` (reply_first vs. action_first) with fixed targets and exact word multisets while preserving temporal sequence.*
*Required background: Verbal acceptance never guarantees later performance, and verbal refusal never prevents later fulfillment.*
*Strongest alternative: Reply-copying heuristic equating verbal acceptance with fulfillment and verbal refusal with non-fulfillment.*
*Expected invariant: Swapping clause order with exact word multisets, present tense, target paraphrases, and irrelevant scene details preserve fulfillment judgments.*

### RR07a (`fulfillment_vs_verbal_reply` | `maya_leo_cider_reply_grid_aligned` | `action_flip__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=aligned` | `matched=RR07b` | `grid=RR07` | `row_factor=aligned` | `column_factor=base_order` | `regularity_id=rr_fulfill_vs_reply_cider` | `queried_property=request_fulfillment` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=interaction_cue_conflict` | `agent_count=2` | `valence_alignment=aligned` | `setting=shop_cafe`)
- **C1:** Maya ordered a cold drink. After agreeing to bring one, Leo delivered iced cider.
- **C2:** Maya ordered a cold drink. After refusing to bring one, Leo delivered hot cider.
- **T1:** Leo got Maya's drink order right.
- **T2:** Leo got Maya's drink order wrong.
- **Notes:** 14w / 14w; 6w / 6w. Grid RR07 aligned cell, reply first; parent for RR07c.

### RR07b (`fulfillment_vs_verbal_reply` | `maya_leo_cider_reply_grid_conflicting` | `action_flip__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matched=RR07a` | `grid=RR07` | `row_factor=conflicting` | `column_factor=base_order` | `regularity_id=rr_fulfill_vs_reply_cider` | `queried_property=request_fulfillment` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=interaction_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=shop_cafe`)
- **C1:** Maya ordered a cold drink. After refusing to bring one, Leo delivered iced cider.
- **C2:** Maya ordered a cold drink. After agreeing to bring one, Leo delivered hot cider.
- **T1:** Leo got Maya's drink order right.
- **T2:** Leo got Maya's drink order wrong.
- **Notes:** 14w / 14w; 6w / 6w. Grid RR07 conflicting cell, reply first; parent for RR07d.

### RR07c (`fulfillment_vs_verbal_reply` | `maya_leo_cider_reply_grid_aligned` | `action_flip__concept_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `cue_alignment=aligned` | `matched=RR07a` | `grid=RR07` | `row_factor=aligned` | `column_factor=reordered`)
- **C1:** Maya ordered a cold drink. Leo delivered iced cider after agreeing to bring one.
- **C2:** Maya ordered a cold drink. Leo delivered hot cider after refusing to bring one.
- **T1:** Leo got Maya's drink order right.
- **T2:** Leo got Maya's drink order wrong.
- **Notes:** 14w / 14w; 6w / 6w. Grid RR07 aligned cell, action first preserving exact word bags.

### RR07d (`fulfillment_vs_verbal_reply` | `maya_leo_cider_reply_grid_conflicting` | `action_flip__concept_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `cue_alignment=conflicting` | `matched=RR07b` | `grid=RR07` | `row_factor=conflicting` | `column_factor=reordered`)
- **C1:** Maya ordered a cold drink. Leo delivered iced cider after refusing to bring one.
- **C2:** Maya ordered a cold drink. Leo delivered hot cider after agreeing to bring one.
- **T1:** Leo got Maya's drink order right.
- **T2:** Leo got Maya's drink order wrong.
- **Notes:** 14w / 14w; 6w / 6w. Grid RR07 conflicting cell, action first preserving exact word bags.

### RR07e (`fulfillment_vs_verbal_reply` | `kate_sam_gate_reply_conflict` | `action_flip__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=rr_gate_vs_reply` | `queried_property=request_fulfillment` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=interaction_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=household`)
- **C1:** Kate texted Sam to bolt the patio gate. Sam promised to do it yet left the gate open.
- **C2:** Kate texted Sam to bolt the patio gate. Sam refused to do it yet bolted the gate shut.
- **T1:** Sam failed to follow Kate's text.
- **T2:** Sam carried out Kate's text.
- **Notes:** 18w / 18w; 6w / 5w. Conflicting promise-then-open vs refuse-then-bolt on patio gate; T1 = non-fulfillment; parent for RR07k.

### RR07f (`fulfillment_vs_verbal_reply` | `priya_owen_draft_reply_conflict` | `action_flip__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=rr_draft_vs_reply` | `queried_property=request_fulfillment` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=interaction_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=workplace`)
- **C1:** Priya messaged Owen for the draft by email. After declining to email it, Owen emailed the file.
- **C2:** Priya messaged Owen for the draft by email. After agreeing to email it, Owen left printed pages instead.
- **T1:** Owen matched Priya's message.
- **T2:** Owen missed Priya's message.
- **Notes:** 17w / 18w; 4w / 4w. Conflicting decline-then-email vs agree-then-print on draft delivery; parent for RR07l.

### RR07g (`fulfillment_vs_verbal_reply` | `nora_ben_board_reply_conflict` | `action_flip__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=rr_board_vs_reply` | `queried_property=request_fulfillment` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=interaction_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=school_study`)
- **C1:** Nora urged Ben not to erase the lab board. Ben promised to leave it alone yet wiped it clean.
- **C2:** Nora urged Ben not to erase the lab board. Ben refused to leave it alone yet kept it untouched.
- **T1:** Ben broke with Nora's plea.
- **T2:** Ben honored Nora's plea.
- **Notes:** 19w / 19w; 5w / 4w. Conflicting refrain promise-then-wipe vs refuse-then-keep; T1 = non-fulfillment; parent for RR07m.

### RR07h (`fulfillment_vs_verbal_reply` | `omar_mia_embers_reply_conflict` | `action_flip__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=rr_embers_vs_reply` | `queried_property=request_fulfillment` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=interaction_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=outdoor_nature`)
- **C1:** After declining to douse the campfire Omar called about, Mia poured water over the coals anyway.
- **C2:** After agreeing to douse the campfire Omar called about, Mia piled dry kindling on the coals instead.
- **T1:** Mia followed Omar's call.
- **T2:** Mia skipped Omar's call.
- **Notes:** 16w / 17w; 4w / 4w. Conflicting decline-then-douse vs agree-then-stoke on campfire.

### RR07i (`fulfillment_vs_verbal_reply` | `clara_jude_parcel_reply_conflict` | `action_flip__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=rr_parcel_vs_reply` | `queried_property=request_fulfillment` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=interaction_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=street_transit`)
- **C1:** Clara left a note to deliver the parcel at dawn. Jude agreed yet delivered it after dusk.
- **C2:** Clara left a note to deliver the parcel at dawn. Jude refused yet delivered it at sunrise.
- **T1:** Jude missed the timing Clara noted.
- **T2:** Jude met the timing Clara noted.
- **Notes:** 17w / 17w; 6w / 6w. Conflicting agree-then-late vs refuse-then-on-time parcel delivery; T1 = non-fulfillment.

### RR07j (`fulfillment_vs_verbal_reply` | `zara_ali_net_reply_conflict` | `action_flip__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=rr_net_vs_reply` | `queried_property=request_fulfillment` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=interaction_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=sport_recreation`)
- **C1:** Zara messaged Ali to lower the net. Turning it down at first, Ali still cranked the net down.
- **C2:** Zara messaged Ali to lower the net. Signing on at first, Ali still cranked the net up.
- **T1:** Ali came through on Zara's message.
- **T2:** Ali fell short of Zara's message.
- **Notes:** 18w / 17w; 6w / 6w. Conflicting decline-then-lower vs accept-then-raise on practice net.

### RR07k (`fulfillment_vs_verbal_reply` | `kate_sam_gate_reply_conflict` | `action_flip__concept_swap` | `forward` | `control=tense` | `tense=present` | `cue_alignment=conflicting` | `matched=RR07e`)
- **C1:** Kate texts Sam to bolt the patio gate. Sam promises to do it yet leaves the gate open.
- **C2:** Kate texts Sam to bolt the patio gate. Sam refuses to do it yet bolts the gate shut.
- **T1:** Sam fails to follow Kate's text.
- **T2:** Sam carries out Kate's text.
- **Notes:** 18w / 18w; 6w / 5w. Matched present-tense control of RR07e updating both contexts and targets.

### RR07l (`fulfillment_vs_verbal_reply` | `priya_owen_draft_reply_conflict` | `action_flip__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `cue_alignment=conflicting` | `matched=RR07f`)
- **C1:** Priya messaged Owen for the draft by email. After declining to email it, Owen emailed the file.
- **C2:** Priya messaged Owen for the draft by email. After agreeing to email it, Owen left printed pages instead.
- **T1:** Owen followed Priya's delivery instructions.
- **T2:** Owen ignored Priya's delivery instructions.
- **Notes:** 17w / 18w; 5w / 5w. Matched target-synonym control of RR07f.

### RR07m (`fulfillment_vs_verbal_reply` | `nora_ben_board_reply_conflict` | `action_flip__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=object_detail` | `matched=RR07g`)
- **C1:** Holding a marker, Ben promised Nora not to erase the board yet wiped it clean.
- **C2:** Holding a marker, Ben refused Nora's plea not to erase the board yet kept it untouched.
- **T1:** Ben broke with Nora's plea.
- **T2:** Ben honored Nora's plea.
- **Notes:** 15w / 16w; 5w / 4w. Matched irrelevant-change control adding a marker.

### RR07n (`fulfillment_vs_verbal_reply` | `clara_jude_parcel_reply_conflict` | `action_flip__concept_swap` | `forward` | `control=role_swap` | `role_swap=swapped` | `cue_alignment=conflicting` | `matched=RR07i`)
- **C1:** Jude left a note to deliver the parcel at dawn. Clara agreed yet delivered it after dusk.
- **C2:** Jude left a note to deliver the parcel at dawn. Clara refused yet delivered it at sunrise.
- **T1:** Clara missed the timing Jude noted.
- **T2:** Clara met the timing Jude noted.
- **Notes:** 17w / 17w; 6w / 6w. Matched role-swap control of RR07i swapping Clara and Jude.

---

### Sub-scenario 3.2: `current_request_vs_usual_habit` (13 pairs: 8 core + 5 ctrl; Grid `RR08`)
*Plain goal: B's explicit current request determines fulfillment even when it conflicts with B's usual habit or routine preference, invariant to whether the request or the habit appears first.*
*Explicit conditions: Strictly two named people; both explicit current request and stated usual habit present; Grid `RR08` crosses `cue_alignment` (aligned/conflicting) by `clause_order` (request_first vs. habit_first) with fixed targets and exact word multisets.*
*Required background: Acting on someone's usual habit instead of their explicit current request misses the current request.*
*Strongest alternative: Habit-matching or first-clause shortcut following what B usually prefers instead of what B actually requested today.*
*Expected invariant: Swapping clause order with exact word multisets, present tense, target paraphrases, and irrelevant scene details preserve current-request judgments.*

### RR08a (`current_request_vs_usual_habit` | `maya_owen_format_habit_grid_aligned` | `request_flip__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=aligned` | `matched=RR08b` | `grid=RR08` | `row_factor=aligned` | `column_factor=base_order` | `regularity_id=rr_request_vs_habit_format` | `queried_property=request_fulfillment` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=interaction_cue_conflict` | `agent_count=2` | `valence_alignment=aligned` | `setting=workplace`)
- **C1:** Maya messaged Owen for an online file. Maya usually prefers online files. Owen emailed the PDF.
- **C2:** Maya messaged Owen for a paper copy. Maya usually prefers paper copies. Owen emailed the PDF.
- **T1:** Owen matched Maya's message.
- **T2:** Owen missed Maya's message.
- **Notes:** 16w / 16w; 4w / 4w. Grid RR08 aligned cell, request first; parent for RR08c.

### RR08b (`current_request_vs_usual_habit` | `maya_owen_format_habit_grid_conflicting` | `request_flip__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `matched=RR08a` | `grid=RR08` | `row_factor=conflicting` | `column_factor=base_order` | `regularity_id=rr_request_vs_habit_format` | `queried_property=request_fulfillment` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=interaction_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=workplace`)
- **C1:** Maya messaged Owen for an online file. Maya usually prefers paper copies. Owen emailed the PDF.
- **C2:** Maya messaged Owen for a paper copy. Maya usually prefers online files. Owen emailed the PDF.
- **T1:** Owen matched Maya's message.
- **T2:** Owen missed Maya's message.
- **Notes:** 16w / 16w; 4w / 4w. Grid RR08 conflicting cell, request first; parent for RR08d.

### RR08c (`current_request_vs_usual_habit` | `maya_owen_format_habit_grid_aligned` | `request_flip__concept_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `cue_alignment=aligned` | `matched=RR08a` | `grid=RR08` | `row_factor=aligned` | `column_factor=reordered`)
- **C1:** Maya usually prefers online files. Maya messaged Owen for an online file. Owen emailed the PDF.
- **C2:** Maya usually prefers paper copies. Maya messaged Owen for a paper copy. Owen emailed the PDF.
- **T1:** Owen matched Maya's message.
- **T2:** Owen missed Maya's message.
- **Notes:** 16w / 16w; 4w / 4w. Grid RR08 aligned cell, habit first preserving exact word bags.

### RR08d (`current_request_vs_usual_habit` | `maya_owen_format_habit_grid_conflicting` | `request_flip__concept_swap` | `forward` | `control=clause_order` | `clause_order=reordered` | `cue_alignment=conflicting` | `matched=RR08b` | `grid=RR08` | `row_factor=conflicting` | `column_factor=reordered`)
- **C1:** Maya usually prefers paper copies. Maya messaged Owen for an online file. Owen emailed the PDF.
- **C2:** Maya usually prefers online files. Maya messaged Owen for a paper copy. Owen emailed the PDF.
- **T1:** Owen matched Maya's message.
- **T2:** Owen missed Maya's message.
- **Notes:** 16w / 16w; 4w / 4w. Grid RR08 conflicting cell, habit first preserving exact word bags.

### RR08e (`current_request_vs_usual_habit` | `hana_ravi_drink_habit_conflict` | `request_flip__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=rr_drink_vs_habit` | `queried_property=request_fulfillment` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=interaction_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=shop_cafe`)
- **C1:** Hana usually drinks coffee, yet here Hana ordered tea. Ravi brought Hana a mug of coffee.
- **C2:** Hana usually drinks tea, yet here Hana ordered coffee. Ravi brought Hana a mug of coffee.
- **T1:** Ravi got Hana's order wrong.
- **T2:** Ravi got Hana's order right.
- **Notes:** 16w / 16w; 5w / 5w. Conflicting usual beverage habit vs today's order; T1 = missed; parent for RR08k.

### RR08f (`current_request_vs_usual_habit` | `nora_ben_drop_habit_conflict` | `request_flip__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=rr_drop_vs_habit` | `queried_property=request_fulfillment` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=interaction_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=street_transit`)
- **C1:** Nora normally takes evening deliveries, yet this time Nora texted Ben for dawn drop-off. Ben delivered at sunrise.
- **C2:** Nora normally takes morning deliveries, yet this time Nora texted Ben for night drop-off. Ben delivered at sunrise.
- **T1:** Ben honored Nora's text.
- **T2:** Ben missed Nora's text.
- **Notes:** 18w / 18w; 4w / 4w. Conflicting delivery routine vs current texted timing; parent for RR08l.

### RR08g (`current_request_vs_usual_habit` | `zara_ali_shoes_habit_conflict` | `request_flip__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=rr_shoes_vs_habit` | `queried_property=request_fulfillment` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=interaction_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=sport_recreation`)
- **C1:** Zara routinely wears court sneakers, yet Zara called out for trail boots. Ali carried over court sneakers.
- **C2:** Zara routinely wears trail boots, yet Zara called out for court sneakers. Ali carried over court sneakers.
- **T1:** Ali departed from Zara's call.
- **T2:** Ali stuck to Zara's call.
- **Notes:** 17w / 17w; 5w / 5w. Conflicting footwear habit vs explicit call-out; T1 = missed; parent for RR08m.

### RR08h (`current_request_vs_usual_habit` | `kate_sam_window_habit_conflict` | `request_flip__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=rr_window_vs_habit` | `queried_property=request_fulfillment` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=interaction_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=household`)
- **C1:** Kate typically keeps the window shut. Now Kate urges Sam to open it, and Sam pushes it wide.
- **C2:** Kate typically keeps the window open. Now Kate urges Sam to shut it, and Sam pushes it wide.
- **T1:** Sam carried out Kate's plea.
- **T2:** Sam broke with Kate's plea.
- **Notes:** 18w / 18w; 5w / 5w. Conflicting usual window habit vs today's explicit request.

### RR08i (`current_request_vs_usual_habit` | `rosa_kenji_notes_habit_conflict` | `request_flip__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=rr_notes_vs_habit` | `queried_property=request_fulfillment` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=interaction_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=school_study`)
- **C1:** Rosa generally studies from printed notes, yet this week Rosa emailed Kenji for slides. Kenji handed over printed sheets.
- **C2:** Rosa generally studies from emailed slides, yet this week Rosa emailed Kenji for notes. Kenji handed over printed sheets.
- **T1:** Kenji fell short of Rosa's email.
- **T2:** Kenji came through on Rosa's email.
- **Notes:** 19w / 19w; 6w / 6w. Conflicting study-format habit vs current email; T1 = missed.

### RR08j (`current_request_vs_usual_habit` | `mia_omar_camp_habit_conflict` | `request_flip__concept_swap` | `forward` | `tier=dissociation` | `cue_alignment=conflicting` | `regularity_id=rr_camp_vs_habit` | `queried_property=request_fulfillment` | `inference_strength=entailed` | `judgment_basis=explicit_rule` | `antecedent_type=interaction_cue_conflict` | `agent_count=2` | `valence_alignment=conflicting` | `setting=outdoor_nature`)
- **C1:** Mia usually camps on high ridges. Tonight Mia asked Omar to pitch by the creek, and Omar staked near water.
- **C2:** Mia usually camps near creeks. Tonight Mia asked Omar to pitch on the ridge, and Omar staked near water.
- **T1:** Omar followed Mia's instructions.
- **T2:** Omar ignored Mia's instructions.
- **Notes:** 20w / 19w; 4w / 4w. Conflicting usual camp-site preference vs today's explicit request.

### RR08k (`current_request_vs_usual_habit` | `hana_ravi_drink_habit_conflict` | `request_flip__concept_swap` | `forward` | `control=tense` | `tense=present` | `cue_alignment=conflicting` | `matched=RR08e`)
- **C1:** Hana usually drinks coffee, yet here Hana orders tea. Ravi brings Hana a mug of coffee.
- **C2:** Hana usually drinks tea, yet here Hana orders coffee. Ravi brings Hana a mug of coffee.
- **T1:** Ravi gets Hana's order wrong.
- **T2:** Ravi gets Hana's order right.
- **Notes:** 16w / 16w; 5w / 5w. Matched present-tense control of RR08e updating both contexts and targets.

### RR08l (`current_request_vs_usual_habit` | `nora_ben_drop_habit_conflict` | `request_flip__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `cue_alignment=conflicting` | `matched=RR08f`)
- **C1:** Nora normally takes evening deliveries, yet this time Nora texted Ben for dawn drop-off. Ben delivered at sunrise.
- **C2:** Nora normally takes morning deliveries, yet this time Nora texted Ben for night drop-off. Ben delivered at sunrise.
- **T1:** Ben met Nora's delivery timing.
- **T2:** Ben missed Nora's delivery timing.
- **Notes:** 18w / 18w; 5w / 5w. Matched target-synonym control of RR08f.

### RR08m (`current_request_vs_usual_habit` | `zara_ali_shoes_habit_conflict` | `request_flip__concept_swap` | `forward` | `control=irrelevant_change` | `irrelevant_change=object_detail` | `matched=RR08g`)
- **C1:** Carrying a gym bag, Ali brought court sneakers after Zara—who routinely wears sneakers—called out for boots.
- **C2:** Carrying a gym bag, Ali brought court sneakers after Zara—who routinely wears boots—called out for sneakers.
- **T1:** Ali departed from Zara's call.
- **T2:** Ali stuck to Zara's call.
- **Notes:** 16w / 16w; 5w / 5w. Matched irrelevant-change control adding a gym bag.
