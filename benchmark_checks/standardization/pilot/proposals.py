"""Small design proposals, kept outside the benchmark. Save to a new folder."""
from packets import all_rows, save
from pathlib import Path
import sys, random, itertools, re

def candidates():
    entries=[]
    for r in all_rows():
        if r.get('grid')!='RR07':
            continue
        for hot in (False,True):
            c=[r['Context1'],r['Context2']]
            if hot:
                # Keep the answer diagonal and the cue aligned to the new key.
                c=[s.replace('cold drink','hot drink').replace('iced cider','warm_placeholder').replace('hot cider','iced cider').replace('warm_placeholder','hot cider') for s in c]
            entries.append((r['pair_id']+('_hot' if hot else '_cold'), 'RR07', 'hot' if hot else 'cold',
                r['row_factor'],r['column_factor'], *c,r['Target1'],r['Target2']))
    for name, reference in [('HH10','name'),('HH10','date'),('TI12','access')]:
        for order,conflict in itertools.product((0,1),repeat=2):
            queries=[]
            for neg in (0,1):
                if name=='HH10':
                    opposite='date' if reference=='name' else 'name'
                    before,after=(reference,opposite) if neg else (opposite,reference)
                    initial=f'Kate needs folders in {reference} order.'
                    evidence=f'Nora switches them from {before} order to {after} order.'
                    cue='Nora frowns coldly.' if conflict^neg else 'Nora smiles warmly.'
                    targets=('Nora reduced the sorting Kate needs to do.', 'Nora increased the sorting Kate needs to do.')
                else:
                    initial='Sam needs the shed. Kate asks Sam to sweep.'
                    evidence="Kate will lock it regardless of Sam's choice." if neg else 'Kate will lock it unless Sam sweeps.'
                    cue='Sam feels calm.' if conflict^neg else 'Sam feels nervous.'
                    targets=('Kate uses shed access to pressure Sam.', 'Kate asks without using shed access as leverage.')
                queries.append(' '.join([initial,*([cue,evidence] if order else [evidence,cue])]))
            entries.append((name+'_'+reference+'_'+str(order)+str(conflict),name,reference,
                ('aligned','conflicting')[conflict],('base_order','reordered')[order],*queries,*targets))
    names='id grid reference alignment order C1 C2 T1 T2'.split()
    for rec in entries:
        r=dict(zip(names,rec))
        r['key_C1'],r['key_C2']='T1','T2'
        r['status']='unchanged' if r['reference']=='cold' else 'draft'
        yield r

def build(out):
    out.mkdir(parents=True,exist_ok=True)
    rows=list(candidates())
    assert len({r['id'] for r in rows})==len(rows)==20
    for r in rows:
        for side,limit in [('C',20),('T',12)]:
            a,b=[len(r[side+j].split()) for j in '12']
            assert max(a,b)<=limit and abs(a-b)<=2, r['id']
    save(out/'proposals.csv',rows)
    # One example of each key per grid and reference in each task.
    rng=random.Random(905)
    subset=[]
    for g in sorted(set(r['reference'] for r in rows)):
        for conflict in (0,1):
            group=[r for r in rows if r['reference']==g and r['alignment']==('aligned','conflicting')[conflict]]
            j=str(1+((conflict+len(g))%2))
            subset.append((rng.choice(group),j))
    keys=[]
    for name,prefix in [('reader','V'),('comparison','W')]:
        rng.shuffle(subset)
        displays=list('AB'*5)
        rng.shuffle(displays)
        packet=[]
        for i,(r,j) in enumerate(subset):
            letter=displays[i]
            tag=prefix+str(1+i).zfill(2)
            a,b='CT' if name=='reader' else 'TC'
            options=[r[b+j],r[b+str(3-int(j))]]
            if letter=='B': options.reverse()
            packet.append(dict(tag=tag,prompt=r[a+j],A=options[0],B=options[1]))
            keys.append(dict(tag=tag,item=r['id'],context=j,target='T'+j,answer=letter))
        save(out/(name+'.csv'),packet)
    save(out/'key.csv',keys)

if __name__=='__main__':
    build(Path(sys.argv[1]))
