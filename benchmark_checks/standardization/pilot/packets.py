"""Rebuild the three pilot packets and private mappings. Use an empty output directory."""
import csv, json, random, sys
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3] / 'moonshotGPT'
SOURCE = ROOT / 'data/social_interactions_pilot/generated/pairs.jsonl'
DIGEST = 'c09d93530ba9a46c8f131961ea4bd2fa76c88af00efc747d559e3de2f7bad1b3'

def all_rows():
    raw = SOURCE.read_bytes()
    if sha256(raw).hexdigest() != DIGEST:
        raise ValueError('Use Social Interactions v0.1 with the original hash')
    return list(map(json.loads, raw.splitlines()))

def save(path, rows):
    with path.open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

def build(out):
    out.mkdir(parents=True, exist_ok=True)
    grids = [r for r in all_rows() if r.get('grid')]
    assert len(grids) == 36
    save(out/'design.csv', [{k:r[k] for k in ('grid','pair_id','row_factor','column_factor','Context1','Context2','Target1','Target2','correct_target_for_context1','correct_target_for_context2')} for r in grids])
    rng = random.Random(88429)
    samples = []
    for grid in sorted(set(r['grid'] for r in grids)):
        flip = rng.randrange(2)
        for a,align in enumerate(('aligned','conflicting')):
            col = ('base_order','reordered')[flip ^ a]
            r, = [r for r in grids if (r['grid'],r['row_factor'],r['column_factor'])==(grid,align,col)]
            j = str(rng.randint(1,2))
            samples.append((r,j,r['correct_target_for_context'+j]))
    keys = []
    for name, prefix in [('reader','R'),('comparison','C')]:
        rng.shuffle(samples)
        packet = []
        for i,(r,j,t) in enumerate(samples,1):
            ctx = 'Context'+j
            prompt, options, key = (ctx,['Target1','Target2'],t) if prefix=='R' else (t,['Context1','Context2'],ctx)
            rng.shuffle(options)
            tag = prefix+str(i).zfill(2)
            packet.append(dict(tag=tag,prompt=r[prompt],A=r[options[0]],B=r[options[1]]))
            keys.append(dict(tag=tag,item=r['pair_id'],context=j,target=t,answer='AB'[options.index(key)]))
        save(out/(name+'.csv'),packet)
    save(out/'key.csv',keys)

if __name__ == '__main__':
    build(Path(sys.argv[1]))
