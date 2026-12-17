# Growing and shrinking · Physical Relations

[Cue inventory](growth_cue_review.md) · [Size scoring](README.md)

## Fixed references

Scored pairs for G06 and G07. Each pair has two contexts and the same two possible answers. The table shows the intended matches. G06a–b correspond to S03f–g and G07a–c to S03h–j in the [active release](generated/review.md). Edit [the generator](generate.py) to change the scored text.

## G06 · Passing through an opening

| Pair | Context | Intended answer |
|---|---|---|
| G06a | The round snowball used to fit through the jar opening. Now it's too wide. | The snowball got bigger. |
| G06a | The round snowball used to be too wide for the jar opening. Now it fits. | The snowball got smaller. |
| G06b | The round snowball is too wide for the jar opening now. It used to fit. | The snowball got bigger. |
| G06b | The round snowball fits through the jar opening now. It used to be too wide. | The snowball got smaller. |

G06b gives the latest observation first. Both pairs assume the same jar and a round snowball tested without squeezing. Check whether the change in fit is clear in either sentence order.

## G07 · Clothing fit

| Pair | Context | Intended answer |
|---|---|---|
| G07a | The sweater now fits more tightly around the same plastic doll's waist. | The sweater got narrower at the waist. |
| G07a | The sweater now fits more loosely around the same plastic doll's waist. | The sweater got wider at the waist. |
| G07b | The sweater got narrower at the waist. Mia puts it back on the same plastic doll. | It fits more tightly now. |
| G07b | The sweater got wider at the waist. Mia puts it back on the same plastic doll. | It fits more loosely now. |
| G07c | The skirt sits at the doll's waist. It used to reach her knees. Now it reaches her ankles. | The skirt got longer. |
| G07c | The skirt sits at the doll's waist. It used to reach her ankles. Now it reaches her knees. | The skirt got shorter. |

G07a and G07b test opposite directions of inference. They assume the sweater's stretch and the layers underneath stay the same. G07c tests length with the waistband in the same place. Both contexts use exactly the same words.


## One-step size changes

S03k–z are active in Size v0.12. The examples below show the answer key. Each context is evaluated against both answers from its pair.

### Constraints

- Use one familiar object or collection and one change. Keep any reference fixed. Ask for one inference about size, length, width or height.
- Use everyday language and standalone contexts. Avoid digits, formulas and technical terms. Limit each context to 20 words and each answer to 12. Allow at most two words of difference between contexts and between answers.
- Keep two contexts and two fixed answers per pair. The preferred answer must reverse when the situation changes. Give growth and shrinkage equal turns as the first answer within each sub-scenario.
- For time comparisons, use the same words in the two contexts. Reverse the time assignment of the two sizes. In the control, mention the later state first without changing the event or key.
- For actions, change only the addition or removal event. In the control, paraphrase the actions while preserving the object, outcomes and key.
- Use four scenes per sub-scenario. Split each scene's weight between its original and control. Keep a scene together in any training and evaluation split.
- Record ordinary assumptions. The balloon, leaves and yarn pairs are plausible under everyday conditions. They rely on balloon stretch or similar packing. The other examples use fixed references or an outer layer of snow.

### Temporal size comparison

| Pair | Context | Intended answer |
|---|---|---|
| S03k | Earlier the balloon was the size of a grape. Now it's the size of a melon. | The balloon grew. |
| S03k | Earlier the balloon was the size of a melon. Now it's the size of a grape. | The balloon shrank. |
| S03l | Now the balloon is the size of a melon. Earlier it was the size of a grape. | The balloon grew. |
| S03l | Now the balloon is the size of a grape. Earlier it was the size of a melon. | The balloon shrank. |
| S03m | At first the toy train was longer than the bridge. Now it's shorter than the bridge. | The train got shorter. |
| S03m | At first the toy train was shorter than the bridge. Now it's longer than the bridge. | The train got longer. |
| S03n | Now the toy train is shorter than the bridge. At first it was longer than the bridge. | The train got shorter. |
| S03n | Now the toy train is longer than the bridge. At first it was shorter than the bridge. | The train got longer. |
| S03o | Yesterday the stack of books was shorter than the lamp. Today it's taller than the lamp. | The stack got taller. |
| S03o | Yesterday the stack of books was taller than the lamp. Today it's shorter than the lamp. | The stack got shorter. |
| S03p | Today the stack of books is taller than the lamp. Yesterday it was shorter than the lamp. | The stack got taller. |
| S03p | Today the stack of books is shorter than the lamp. Yesterday it was taller than the lamp. | The stack got shorter. |
| S03q | This morning the puddle was wider than the bench. Now it's narrower than the bench. | The puddle got narrower. |
| S03q | This morning the puddle was narrower than the bench. Now it's wider than the bench. | The puddle got wider. |
| S03r | Now the puddle is narrower than the bench. This morning it was wider than the bench. | The puddle got narrower. |
| S03r | Now the puddle is wider than the bench. This morning it was narrower than the bench. | The puddle got wider. |

### Addition and removal

| Pair | Context | Intended answer |
|---|---|---|
| S03s | Maya adds a layer of snow to the snowball. | The snowball gets bigger. |
| S03s | Maya removes a layer of snow from the snowball. | The snowball gets smaller. |
| S03t | Maya puts a layer of snow on the snowball. | The snowball gets bigger. |
| S03t | Maya takes a layer of snow off the snowball. | The snowball gets smaller. |
| S03u | Leo lets air out of a partly filled balloon. | The balloon gets smaller. |
| S03u | Leo blows air into a partly filled balloon. | The balloon gets bigger. |
| S03v | Leo releases air from a partly filled balloon. | The balloon gets smaller. |
| S03v | Leo pumps air into a partly filled balloon. | The balloon gets bigger. |
| S03w | Mia rakes leaves onto the pile. | The pile gets bigger. |
| S03w | Mia rakes leaves off the pile. | The pile gets smaller. |
| S03x | Mia puts leaves on the pile. | The pile gets bigger. |
| S03x | Mia takes leaves off the pile. | The pile gets smaller. |
| S03y | Ben unwinds a layer from his ball of yarn. | The ball of yarn gets smaller. |
| S03y | Ben winds a layer onto his ball of yarn. | The ball of yarn gets bigger. |
| S03z | Ben takes a layer off his ball of yarn. | The ball of yarn gets smaller. |
| S03z | Ben wraps a layer around his ball of yarn. | The ball of yarn gets bigger. |
