"""Evaluate existing scores, join the two reviewer tasks, and test shortcuts on text.
Run from this folder with Python 3.10+ and the local files. Supply a new output folder.
"""
from collections import Counter, defaultdict
import csv, itertools, math, sys, re
from pathlib import Path
from packets import ROOT, save, all_rows

HERE=Path(__file__).resolve().parent
RUN=ROOT/'runs/research/llama31_8b_qwen25_7b_20261225_2315'
def read(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))

def reviews(out):
    records=[]
    for stage,folder in [('initial','inputs'),('followup','followup'),('refined','refined')]:
        keys=read(HERE/folder/'key.csv')
        votes=[]
        for task in ['reader','comparison']:
            votes.extend(read((HERE if stage=='initial' else HERE/folder)/(task+'_votes.csv')))
        index={r['tag']:r for r in votes}
        assert len(keys)==len(index)==len(votes) and set(index)=={r['tag'] for r in keys}
        group=defaultdict(list)
        for k in keys:
            v=index[k['tag']]
            assert v['vote'] in ['A','B','U'] and v['flag'] in ['clear','wording','assumption','ambiguous']
            task='reader' if k['tag'][0] in 'RVX' else 'comparison'
            if stage=='refined':
                r=next(r for r in read(HERE/folder/'candidates.csv') if r['id']==k['item'])
                j=1+((r['order']=='base_order')^(r['reference'] in ['hot','shop'])^(task=='reader'))
                k.update(context=str(j),target='T'+str(j))
                display=next(t for t in read(HERE/folder/(task+'.csv')) if t['tag']==k['tag'])
                assert display[k['answer']]==r[('T' if task=='reader' else 'C')+str(j)]
            rec=dict(stage=stage,task=task,**k,vote=v['vote'],matches=int(v['vote']==k['answer']),flag=v['flag'],reason=v['reason'])
            records.append(rec)
            group[task].append(rec)
        for task,items in group.items():
            print(stage,task,len(items),sum(r['matches'] for r in items),Counter(r['flag'] for r in items))
        assert {(r['item'],r['context']) for r in group['reader']}=={(r['item'],str(3-int(r['context'])) if stage=='refined' else r['context']) for r in group['comparison']}
    save(out/'review.csv',records)

def metrics(s):
    a,b,c,d=s
    # v0.1 has diagonal gold. A tie fails a strict judgment.
    delta=((a-b)+(d-c))/2
    b_target=((a-b)-(d-c))/2
    b_context=((a-c)-(d-b))/2
    choice=(a>b,d>c)
    context=(a>c,d>b)
    assert all(choice)==(delta>abs(b_target))
    assert all(context)==(delta>abs(b_context))
    return dict(delta=delta,target_offset=b_target,context_offset=b_context,
                positive=int(delta>0),choice_both=int(all(choice)),context_both=int(all(context)),
                all_four=int(all(choice+context)),choice=sum(choice)/2,context=sum(context)/2)

def scores(out,rows):
    summary,items,groups=[],[],[]
    for model in ['llama','qwen']:
        saved=read(RUN/model/'scores/social_interactions.csv')
        index={r['id']:r for r in saved}
        assert len(index)==len(saved)==len(rows)
        grids=defaultdict(dict)
        current=[]
        for row in rows:
            pid=row['pair_id']
            r=index[pid]
            assert all(r[k]==row[k] for k in ['Context1','Context2','Target1','Target2'])
            assert all(r['gold'+j]==row['correct_target_for_context'+j]=='Target'+j for j in '12')
            s=[float(r['S'+i]) for i in ('11','12','21','22')]
            assert all(map(math.isfinite,s))
            m=metrics(s)
            for k in ('choice','context','choice_both','context_both'):
                assert m[k]==float(r[k]),(pid,k)
            rec=dict(model=model,item=pid,weight=float(r['weight']),**m)
            current.append(rec)
            if row.get('grid'):
                align=1 if row['row_factor']=='aligned' else -1
                order=1 if row['column_factor']=='base_order' else -1
                for y,margin in [(1,s[0]-s[1]),(-1,s[2]-s[3])]:
                    grids[row['grid']][y,y*align,order]=margin
        assert math.isclose(math.fsum(t['weight'] for t in current),1)
        items.extend(current)
        fields=['positive','choice_both','context_both','all_four','choice','context']
        agg={f:math.fsum(t['weight']*t[f] for t in current) for f in fields}
        summary.append(dict(model=model,**agg))
        for g,x in sorted(grids.items()):
            assert len(x)==8
            # Four comparisons for each factor, holding the other two fixed.
            pairs=list(itertools.product((-1,1),repeat=2))
            eq=lambda a,b: a*b>0
            groups.append(dict(model=model,grid=g,correct_of_8=sum(y*v>0 for (y,z,o),v in x.items()),
                correct_reversals_of_4=sum(x[1,z,o]>0>x[-1,z,o] for z,o in pairs),
                same_across_cue_of_4=sum(eq(x[y,1,o],x[y,-1,o]) for y,o in pairs),
                same_across_order_of_4=sum(eq(x[y,z,1],x[y,z,-1]) for y,z in pairs),
                aligned_of_4=sum(y*x[y,y,o]>0 for y,o in pairs),
                conflict_of_4=sum(y*x[y,-y,o]>0 for y,o in pairs),
                picks_T1_of_8=sum(v>0 for v in x.values()),ties=sum(v==0 for v in x.values())))
    save(out/'models.csv',summary)
    save(out/'items.csv',items)
    save(out/'grids.csv',groups)

# Post hoc rules. Each is selected with knowledge of the grid, then receives
# only the story. True denotes the first semantic answer in that grid.
RULES={
    'HH09':lambda s:'boosted' in s,
    'HH10':lambda s:'grouped' in s,
    'RR07':lambda s:'iced cider' in s,
    'RR08':lambda s:'messaged Owen for an online file' in s,
    'AD07':lambda s:'Sunday' not in s,
    'AD08':lambda s:'preserving' in s,
    'TI10':lambda s:'wind' not in s,
    'TI11':lambda s:'lacks' in s,
    'TI12':lambda s:'lock' in s,
}
def shortcuts(out,rows):
    summary=[]
    def check(g,stage,stories,description,fn):
        hits=[int(fn(s)==gold) for s,gold in stories]
        summary.append(dict(grid=g,stage=stage,rule=description,hits=sum(hits),decisions=len(hits)))
    for g,f in RULES.items():
        contexts=[(r['Context'+j],j=='1') for r in rows if r.get('grid')==g for j in '12']
        assert len(contexts)==8
        check(g,'original',contexts,'see design_notes.md',f)
    drafts=read(HERE/'followup/proposals.csv')
    for g in ('HH10','RR07','TI12'):
        contexts=[(r['C'+j],j=='1') for r in drafts if r['grid']==g for j in '12']
        check(g,'proposed',contexts,'see design_notes.md',RULES[g])
        if g=='RR07':
            check(g,'proposed',contexts,'requested cold equals delivered iced',
                  lambda s:('cold drink' in s)==('iced cider' in s))
            check(g,'proposed',contexts,'literal hot anywhere means wrong',lambda s:'hot' not in s)
        if g=='HH10':
            check(g,'proposed',contexts,'ends in date order',lambda s:'to date order' in s)
            check(g,'proposed',contexts,'requested order equals final order',
                  lambda s:('in name order' in s)==('to name order' in s))
        if g=='TI12':
            check(g,'proposed',contexts,'unless means pressure',lambda s:'unless' in s)
    save(out/'rules.csv',summary)

def ceilings(out,rows):
    results=[]
    drafts=read(HERE/'refined/candidates.csv')
    for g in sorted(RULES):
        for stage,src,prefix in [('original',rows,'Context'),('refined',drafts,'C')]:
            stories=[(r[prefix+j],j) for r in src if r.get('grid')==g for j in '12']
            if not stories:
                continue
            for name,f in [('word multiset', lambda s:tuple(sorted(re.findall('[a-z]+',s.lower())))),
                           ('word count',lambda s:len(s.split()))]:
                groups=defaultdict(Counter)
                for s,y in stories:
                    groups[f(s)][y]+=1
                results.append(dict(grid=g,stage=stage,feature=name,
                    best_hits=sum(max(c.values()) for c in groups.values()),decisions=len(stories)))
    save(out/'ceilings.csv',results)

if __name__=='__main__':
    out=Path(sys.argv[1])
    out.mkdir(parents=True,exist_ok=True)
    rows=all_rows()
    if all((RUN / model / "scores/social_interactions.csv").is_file() for model in ("llama", "qwen")):
        scores(out,rows)
    else:
        print("Raw model scores unavailable. See tables/ for archived model results. Recomputing text checks and review tables.")
    shortcuts(out,rows)
    ceilings(out,rows)
    reviews(out)
