"""Small surface associations. No answer keys, IDs, or annotations are inputs."""
from itertools import product
from data.physical_relations_pilot.benchmark_audit import heuristic_solvability as base


def lexicon(positive, negative):
    return {**dict.fromkeys(positive.split(), 1), **dict.fromkeys(negative.split(), -1)}


SPEED = lexicon("fast faster quickly rapidly speeds accelerates farther far long easily coasts",
                "slow slower slowly barely stops short slows stuck still halts")
TEMP = lexicon("hot hotter heated warm warmer steaming scalding boiling",
               "cold colder icy chilled cool cooler frozen chilly")
CHANGE = lexicon("warms heats gains rises warmer heating warmed",
                 "cools chills loses drops colder cooler cooled")
SURFACE = lexicon("slick smooth oily oiled waxed greased icy ice soapy wet polished",
                  "gritty rough dry coarse bare carpet concrete sandpaper")
DIRECTION = lexicon("forward forwards ahead", "backward backwards back")
DISTANCE = lexicon("away apart", "toward towards together")
INTERACTIONS = {
    "light_fast": (lexicon("light lighter lightweight empty hollow", "heavy heavier hefty loaded full solid"), SPEED),
    "small_fast": (lexicon("small tiny little", "big huge large"), SPEED),
    "hard_fast": (lexicon("hard harder strongly firmly", "lightly gently gentle"), SPEED),
    "push_away": (lexicon("push pushes pushed shoves shove", "pull pulls pulled tugs tug"), DISTANCE),
    "opposite_direction": (DIRECTION, {k:-v for k,v in DIRECTION.items()}),
    "soft_gentle": (lexicon("soft foam pillow stretchy airbag long longer gradually",
                             "hard stiff rigid concrete instantly abruptly"),
                    lexicon("gentle gentler gradually smaller less intact longer",
                            "hard harsh sharper greater larger stronger abruptly cracks")),
    "slick_far": (SURFACE, SPEED),
    "slick_slip": (SURFACE, lexicon("slips slip slides sliding skids skid spins budges",
                                    "grips grip holds steady stuck stays pinned still")),
    "hot_warms": (TEMP, CHANGE),
    "warms_hot": (CHANGE, TEMP),
}
RELATIONS = {
    "wide_pass": (lexicon("wide wider larger higher bigger taller", "narrow narrower smaller lower shorter"),
                  lexicon("can fits clears passes", "cannot jams hits stuck")),
    "attached_moves": (lexicon("attached linked connected tied glued clipped fastened tight",
                               "unattached loose unlinked separate untied unclipped touching"),
                       lexicon("moves rises follows rolls travels slides", "stays remains still down")),
    "remove_smaller": (lexicon("removed removes discards discarded breaks cuts spills loses",
                                "keeps turns moves slides rotates rearranges"),
                       lexicon("smaller shorter less decreases", "same equal unchanged")),
    "heavy_down": (lexicon("heavy heavier loaded full", "light lighter empty"),
                   lexicon("drops falls down tips", "rises lifts up")),
}


def nearest(tokens, label, cues):
    """Sign of the closest cue to the first label occurrence. Conflicting ties cancel."""
    pos = tokens.index(label)
    hits = [(abs(i-pos), cues[w]) for i,w in enumerate(tokens) if w in cues]
    if not hits:
        return 0
    distance = min(hits)[0]
    return base.sign(sum(sign for gap,sign in hits if gap == distance))


def temperature_order(c, t):
    """Follow-up diagnostic ignoring all names and objects, even in role swaps."""
    for left, right in ((TEMP, CHANGE), (CHANGE, TEMP)):
        last = next((left[w] for w in reversed(c) if w in left), None)
        first = next((right[w] for w in t if w in right), None)
        if last and first:
            return last * first
    return None


def matrices(contexts, targets, docs, interaction):
    rules = base.scores(contexts, targets, docs)
    if interaction:
        del rules["smaller_number"]
    cs,ts = [[base.words(s) for s in side] for side in (contexts,targets)]
    labels = base.changed(*ts)
    bound = labels and all(set(labels) <= set(c) for c in cs)
    for name,(cue,outcome) in (INTERACTIONS if interaction else RELATIONS).items():
        # Ignore all but the last context cue and first outcome word.
        # For a label swap, use the cue nearest the candidate label instead.
        values = []
        for c,j in product(cs,range(2)):
            sign = (nearest(c,labels[j],cue) if bound else
                    next((cue[w] for w in reversed(c) if w in cue),0))
            outcome_sign = next((outcome[w] for w in ts[j] if w in outcome),0)
            values.append(sign * outcome_sign if sign and outcome_sign else None)
        rules[name] = values
    rules["equal_word"] = [int(bool(set(c) & {"equal","equally","same"}) ==
                               bool(set(t) & {"equal","equally","same"})) for c,t in product(cs,ts)]
    if interaction:
        rules["temperature_order"] = [temperature_order(c,t) for c,t in product(cs,ts)]
    return rules
