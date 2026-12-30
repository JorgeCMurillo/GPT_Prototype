"""Create the final review candidates and validate their crossed factors."""
from proposals import candidates
from packets import save
from pathlib import Path
from collections import Counter
import itertools, sys, random, re

def rows():
    for r in candidates():
        if r['grid']=='TI12':
            continue
        r['status']='draft'
        if r['grid']=='RR07':
            for j in '12':
                k='C'+j
                r[k]=r[k].replace('hot cider','steaming cider')
        yield r
    for place,order,conflict in itertools.product(['shop','shed'],[0,1],[0,1]):
        other='shop' if place=='shed' else 'shed'
        query=[]
        for neg in (0,1):
            a,b=(other,place) if neg else (place,other)
            feeling='calm' if neg^conflict else 'nervous'
            claim=f'Kate tells Sam, “Sweep or I’ll lock the {a}. The {b} closes regardless.”'
            cue=f'Sam feels {feeling}.'
            query.append(' '.join([f'Sam needs the {place}.',*([claim,cue] if not order else [cue,claim])]))
        yield dict(id=f'TI12_{place}_{order}{conflict}',grid='TI12',reference=place,
          alignment=('aligned','conflicting')[conflict],order=('base_order','reordered')[order],
          C1=query[0],C2=query[1],T1='Kate threatens to block needed access if Sam refuses.',
          T2='Sam loses needed access whichever choice Sam makes.',key_C1='T1',key_C2='T2',status='draft')

def parse(g,s):
    # Return the two relevant facts, nuisance cue and wording order as signs.
    if g=='RR07':
        f=('cold drink' in s, 'iced cider' in s, 'agreeing' in s, 'After' in s)
    elif g=='HH10':
        f=('in name order' in s, 'to name order' in s, 'smiles' in s, '. Nora switches' in s and s.endswith(('warmly.','coldly.')))
    else:
        f=('needs the shed' in s,'lock the shed' in s,'nervous' in s,s.endswith(('nervous.','calm.')))
    return tuple(1 if v else -1 for v in f)

def build(out):
    data=list(rows())
    out.mkdir(parents=True,exist_ok=True)
    assert len({r['id'] for r in data})==len(data)==24
    diagnostics=[]
    for g in ['RR07','HH10','TI12']:
        obs={}
        for r in [r for r in data if r['grid']==g]:
            for side,limit in [('C',20),('T',12)]:
                a,b=[len(r[side+j].split()) for j in '12']
                assert max(a,b)<=limit and abs(a-b)<=2,r['id']
            for j in '12':
                s=r['C'+j]
                v=parse(g,s)
                y=1 if j=='1' else -1
                assert v[0]*v[1]==y and (v[2]==y)==(r['alignment']=='aligned')
                assert (v[3]==1)==(r['order']=='base_order')
                assert v not in obs
                obs[v]=(s,y)
        assert set(obs)==set(itertools.product([-1,1],repeat=4))
        for (a,b,c,d),(s,y) in obs.items():
            assert Counter(re.findall("[a-z]+",s.lower()))==Counter(re.findall("[a-z]+",obs[a,b,c,-d][0].lower()))
        for idx,label in [(0,'without reference'),(1,'without outcome')]:
            groups={}
            for v,(s,y) in obs.items():
                groups.setdefault(v[:idx]+v[idx+1:],Counter())[y]+=1
            assert all(counts=={-1:1,1:1} for counts in groups.values())
            diagnostics.append(dict(grid=g,rule=label,hits=sum(max(ct.values()) for ct in groups.values()),decisions=len(obs)))
        tests={'RR07':[('iced means correct',lambda s:'iced' in s),('hot anywhere means wrong',lambda s:'hot' not in s)],
               'HH10':[('date last helps',lambda s:'to date' in s)],
               'TI12':[('lock means threat',lambda s:'lock' in s),('unless means threat',lambda s:'unless' in s)]}
        for label,test in tests[g]:
            diagnostics.append(dict(grid=g,rule=label,hits=sum(test(s)==(y==1) for s,y in obs.values()),decisions=len(obs)))
        diagnostics.append(dict(grid=g,rule='relation of both facts',hits=sum(v[0]*v[1]==y for v,(s,y) in obs.items()),decisions=len(obs)))
    save(out/'candidates.csv',data)
    save(out/'checks.csv',diagnostics)
    rng=random.Random(392)
    keys=[]
    for task,prefix in [('reader','X'),('comparison','Y')]:
        packet=[]
        sample=[r for r in data if r['grid']!='HH10']
        rng.shuffle(sample)
        for i,r in enumerate(sample):
            # Complementary coverage of both target keys across the two tasks.
            j=1+((r['order']=='base_order')^(r['reference'] in ['hot','shop'])^(task=='reader'))
            a,b='CT' if task=='reader' else 'TC'
            options=[r[b+str(j)],r[b+str(3-j)]]
            rng.shuffle(options)
            tag=prefix+str(i+1).zfill(2)
            packet.append(dict(tag=tag,prompt=r[a+str(j)],A=options[0],B=options[1]))
            keys.append(dict(tag=tag,item=r['id'],answer='AB'[options.index(r[b+str(j)])]))
        save(out/(task+'.csv'),packet)
    save(out/'key.csv',keys)

if __name__=='__main__':
    build(Path(sys.argv[1]))
