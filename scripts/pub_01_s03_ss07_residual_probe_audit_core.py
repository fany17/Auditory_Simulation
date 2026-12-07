"""Independent D37 audit primitives. No production imports or ridge fitting."""
from collections import defaultdict
import math

def require(ok, label):
    if not ok:
        raise AssertionError(label)

def mean(values):
    values=list(values)
    require(bool(values), "nonempty mean")
    require(all(math.isfinite(float(x)) for x in values), "finite values")
    return math.fsum(float(x) for x in values)/len(values)

def macro_metrics(rows):
    """Already-scored distinct physical segments -> person mean -> equal people."""
    by_person=defaultdict(list)
    keys=set()
    for row in rows:
        key=(row["record"],int(row["start"]),int(row["stop"]))
        require(key not in keys,"duplicate physical segment")
        keys.add(key)
        require(int(row["stop"])-int(row["start"])==3840,"fixed 60s segment")
        r,mse=float(row["r"]),float(row["mse"])
        require(math.isfinite(r) and -1.000000000001<=r<=1.000000000001,"Pearson range")
        require(math.isfinite(mse) and mse>=0,"nonnegative finite MSE")
        by_person[row["subject"]].append((r,mse))
    people={s:(mean(x[0] for x in rr),mean(x[1] for x in rr)) for s,rr in by_person.items()}
    return dict(r=mean(v[0] for v in people.values()),mse=mean(v[1] for v in people.values()),people=people,segments=len(keys))

def choose(rows, alphas, responses):
    """Reconstruct one outer fold's inner-OOF selection, not a fold-score average.

    Input canonical rows have response identifiers R1024/R2026/R31415/Y.
    Outer-isolation and complete record/segment keys are checked by the final adapter.
    """
    candidates=[]
    expected=None
    for alpha in alphas:
        per_response=[]
        for response in responses:
            rr=[r for r in rows if float(r["alpha"])==float(alpha) and r["response"]==response]
            support={(r["subject"],r["record"],int(r["start"]),int(r["stop"])) for r in rr}
            if expected is None:expected=support
            require(support==expected,"equal inner candidate physical support")
            per_response.append(macro_metrics(rr))
        candidates.append(dict(alpha=float(alpha),r=mean(m["r"] for m in per_response),
                               mse=mean(m["mse"] for m in per_response)))
    require(len(candidates)==len(set(float(a) for a in alphas)),"unique alpha candidates")
    # Exact tie, physical macro r first, then MSE, then larger regularization.
    winner=min(candidates,key=lambda c:(-c["r"],c["mse"],-c["alpha"]))
    return winner,candidates

def validate_train_partition(train_ids, outer_family, validation_family, records):
    require(len(train_ids)==len(set(train_ids)),"unique training records")
    allowed={r["record"] for r in records if r["family"] not in (outer_family,validation_family)}
    require(set(train_ids)==allowed,"all and only permitted TRAIN records")
    by_person=defaultdict(int)
    for r in records:
        if r["record"] in allowed:by_person[r["subject"]]+=int(r["points"])
    require(bool(by_person) and all(n>0 for n in by_person.values()),"positive person support")
    weights={s:1.0/(len(by_person)*n) for s,n in by_person.items()}
    require(math.isclose(math.fsum(weights[s]*n for s,n in by_person.items()),1.0,rel_tol=1e-14),"unit total weight")
    return weights

def synthetic():
    rows=[]
    # A has one segment, B three: candidate .01 wins equal-person scoring,
    # whereas a pooled-segment mean would incorrectly select 1.
    for alpha,ar,br in ((.01,.9,.1),(1.,.2,.5)):
        for response in ("R1024","R2026","R31415","Y"):
            for subject,count,r in (("a",1,ar),("b",3,br)):
                for i in range(count):
                    rows.append(dict(response=response,alpha=alpha,subject=subject,record=subject,
                                     start=i*3840,stop=(i+1)*3840,r=r,mse=1.0))
    w,c=choose(rows,[.01,1.],["R1024","R2026","R31415"])
    require(w["alpha"]==.01 and w["r"]==.5,"equal-person, not segment, selection")
    require(choose(rows,[.01,1.],["Y"])[0]["alpha"]==.01,"single direct response")
    tie=[dict(r,alpha=a,r=.2,mse=m) for a,m in ((.01,2.),(1.,1.),(100.,1.))
         for r in rows if r["alpha"]==.01 and r["response"]=="Y"]
    require(choose(tie,[.01,1.,100.],["Y"])[0]["alpha"]==100.,"MSE then larger alpha exact ties")
    rejected=0
    try:choose(rows+[rows[0]],[.01,1.],["R1024","R2026","R31415"])
    except AssertionError:rejected+=1
    try:choose(rows[1:],[.01,1.],["R1024","R2026","R31415"])
    except AssertionError:rejected+=1
    records=[dict(record=str(i),family=f,subject=s,points=p)
             for i,(f,s,p) in enumerate((("a","x",3840),("b","x",7680),("c","x",3840),("d","y",3840)))]
    weights=validate_train_partition(["2","3"],"a","b",records)
    require(weights["x"]==weights["y"]==1/7680,"train-only equal people")
    try:validate_train_partition(["0","2","3"],"a","b",records)
    except AssertionError:rejected+=1
    require(rejected==3,"duplicate, missing support, and outer leakage rejected")
    return dict(passed=True,rejected_counterexamples=rejected,real_data_reads=0,NN=0,fits=0)
