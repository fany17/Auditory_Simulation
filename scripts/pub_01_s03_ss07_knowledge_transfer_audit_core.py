"""Independent D49 definitions. Only server2203 numerical execution.

No production imports, optimizer, EEG loading, or feature generation in this module.
Scoring/OLS and frozen-Ccap reconstruction retain previously reviewed audit math.
"""
import math
import numpy as np

def score(x, y):
    import numpy as np
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.shape != y.shape or x.ndim != 1 or not x.size:
        raise ValueError('One nonempty common physical scoring interval required')
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('Nonfinite physical scoring input')
    dx, dy = x - x.mean(), y - y.mean()
    denominator = np.linalg.norm(dx) * np.linalg.norm(dy)
    if not np.isfinite(denominator):
        raise ValueError('Nonfinite physical score statistic')
    r = float(np.sum(dx * dy) / denominator) if denominator > 0 else 0.0
    mse = float(np.sum((x - y) ** 2) / len(x))
    if not math.isfinite(r) or abs(r) > 1 + 1e-12 or not math.isfinite(mse):
        raise ValueError('Invalid physical score')
    return dict(r=r, MSE=mse)


def aggregate(blocks):
    people = {}
    for b in blocks:
        people.setdefault(b['subject'], []).append(b)
    if not people:
        raise ValueError('Empty participant support')
    person = []
    for subject in sorted(people):
        rows = people[subject]
        person.append(dict(subject=subject, blocks=len(rows),
                           r=math.fsum(x['r'] for x in rows) / len(rows),
                           MSE=math.fsum(x['MSE'] for x in rows) / len(rows)))
    return dict(r=math.fsum(x['r'] for x in person) / len(person),
                MSE=math.fsum(x['MSE'] for x in person) / len(person), people=person)



def positive_affine(records, flat_path, segments):
    """Six authorized TRAIN OLS audits use saved predictions, never new NN."""
    import numpy as np
    if len(records) != 426 or len(segments) != len(records):
        raise ValueError('All and only 426 TRAIN prediction segments required')
    wave = np.load(flat_path, mmap_mode='r', allow_pickle=False)
    if wave.shape != (24297126,) or wave.dtype != np.float64:
        raise ValueError('Frozen full TRAIN physical FP64 cache required')
    total = 0
    sx, sy = [], []
    for row, segment in zip(records, segments):
        if segment['record'] != row['record'] or segment['start'] != total or segment['stop'] != total + row['common_samples'] or segment['target_path'] != row['envelope_path']:
            raise ValueError('Original TRAIN record ordering and common coordinates')
        x = wave[segment['start']:segment['stop']]
        y = np.load(row['envelope_path'], mmap_mode='r', allow_pickle=False).reshape(-1)
        n = row['common_samples']
        if x.shape != (n,) or x.dtype != np.float64 or not np.isfinite(x).all() or not np.isfinite(y[:n]).all():
            raise ValueError('Frozen complete TRAIN prediction/target support')
        total += n
        sx.append(float(np.sum(x, dtype=np.float64)))
        sy.append(float(np.sum(y[:n], dtype=np.float64)))
    if total != 24297126:
        raise ValueError('All 426 TRAIN records must enter global OLS')
    mx, my = math.fsum(sx) / total, math.fsum(sy) / total
    xx, xy = [], []
    for row, segment in zip(records, segments):
        x = wave[segment['start']:segment['stop']]
        y = np.load(row['envelope_path'], mmap_mode='r', allow_pickle=False).reshape(-1)[:len(x)]
        dx, dy = np.asarray(x, np.float64) - mx, np.asarray(y, np.float64) - my
        xx.append(float(np.dot(dx, dx)))
        xy.append(float(np.dot(dx, dy)))
    denominator = math.fsum(xx)
    if not math.isfinite(denominator) or denominator <= 0:
        return dict(passed=False, reason='zero_or_invalid_prediction_variance', count=total)
    a = math.fsum(xy) / denominator
    b = my - a * mx
    return dict(passed=math.isfinite(a) and math.isfinite(b) and a > 0,
                count=total, a=a, b=b, mean_prediction=mx, mean_target=my,
                centered_xx=denominator, centered_xy=math.fsum(xy))

def physical(z, raw, affine, stats, coefficients, intercept, length):
    n=(length-192)//96+1
    assert z.shape==(n,8,192) and raw.shape==(n,192)
    assert coefficients.shape==(3264,192) and intercept.shape==(192,)
    assert affine['a']>0 and np.isfinite(z).all() and np.isfinite(raw).all()
    base=affine['a']*raw.astype(np.float64)+affine['b']
    native=base.copy()
    def transform(v,i):
        out=(v-stats['mean_'+str(i)])/stats['std_'+str(i)]
        out[:,stats['constant_'+str(i)]]=0
        return out
    if n>4:
        zz=transform(z[4:].astype(np.float64).reshape(n-4,1536),0)
        design=np.concatenate((zz/math.sqrt(1536),transform(base[4:],1)/math.sqrt(192),
                               transform(zz*zz,2)/math.sqrt(1536)),axis=1)
        native[4:]+=design@coefficients+intercept
    numerator=np.zeros(length);denominator=np.zeros(length);h=np.hanning(192)
    for i in range(n):
        start=i*96;numerator[start:start+192]+=native[i]*h;denominator[start:start+192]+=h
    support=denominator>0
    numerator[support]/=denominator[support]
    assert np.isfinite(native).all() and np.isfinite(numerator).all()
    return numerator,support,native



def masked_mse(pred, target, mask):
    pred=np.asarray(pred,dtype=np.float64);target=np.asarray(target,dtype=np.float64)
    mask=np.asarray(mask)
    if pred.shape!=target.shape or pred.shape!=mask.shape or mask.dtype!=np.bool_ or not mask.any():
        raise ValueError('Identical arrays and nonempty bool support required')
    # Index before arithmetic: excluded teacher positions must not enter a loss.
    a,b=pred[mask],target[mask]
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('Nonfinite selected auxiliary point')
    delta=a-b;count=int(mask.sum());grad=np.zeros_like(pred)
    grad[mask]=2*delta/count
    return float(np.dot(delta,delta)/count),grad,count


def objective_reference(heads, target, teacher, mask, role):
    """Float64 loss and analytic output gradients from the frozen objective."""
    if role not in ('G','D') or set(heads)!=set(('fused','local','context')):
        raise ValueError('Exactly frozen role and three envelope heads')
    y=np.asarray(target,dtype=np.float64)
    if y.ndim!=3 or y.shape[1]!=1 or not np.isfinite(y).all():
        raise ValueError('Finite [batch,1,time] targets required')
    total=0.;gradients={};components={}
    for name,weight in [('fused',1.),('local',.1),('context',.1)]:
        p=np.asarray(heads[name],dtype=np.float64)
        if p.shape!=y.shape or not np.isfinite(p).all():raise ValueError('Aligned finite output')
        a=p-p.mean(axis=-1,keepdims=True);b=y-y.mean(axis=-1,keepdims=True)
        vp=np.mean(a*a,axis=-1,keepdims=True)+1e-8
        vt=np.mean(b*b,axis=-1,keepdims=True)+1e-8
        cov=np.mean(a*b,axis=-1,keepdims=True);den=np.sqrt(vp*vt)
        loss=float(np.mean(1-cov/den));components[name+'_PCC']=loss
        derivative=-(b-cov*a/vp)/(y.shape[-1]*den*y.shape[0])
        gradients[name]=weight*derivative;total+=weight*loss
    mse,gy,count=masked_mse(heads['fused'],y,mask)
    components['true_MSE']=mse;components['valid_points']=count
    if role=='G':total+=.1*mse;gradients['fused']+=.1*gy
    else:
        mq,gq,cq=masked_mse(heads['fused'],teacher,mask)
        assert cq==count
        components['teacher_MSE']=mq;total+=.05*mse+.05*mq
        gradients['fused']+=.05*gy+.05*gq
    return total,gradients,components
