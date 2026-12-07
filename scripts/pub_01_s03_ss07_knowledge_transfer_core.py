"""D49 only new mathematics: record-key join, common support, fixed masked losses."""
from bisect import bisect_right
import numpy as np
import torch


def require(value,message):
    if not value:raise RuntimeError(message)


def joined(student,old):
    index={r['record']:r for r in old}
    require(len(index)==len(old)==len(student),'Unique complete record sets')
    require(set(index)=={r['record'] for r in student},'Same original record cohort')
    result=[]
    for row in student:
        source=index[row['record']]
        require(all(row[k]==source[k] for k in ['subject','common_samples','eeg_path','envelope_path']),'Same keyed physical coordinates')
        require(source['readout_windows']==(row['common_samples']-192)//96+1,'Original native geometry')
        result.append(source)
    return result


def support(n):
    mask=np.zeros(n,dtype=bool);mask[1:((n-192)//96)*96+191]=True
    return mask


def affine_once(raw,coef,*,already_affined=False):
    require(not already_affined,'Old physical cache has not already received affine')
    a,b=coef;require(np.isfinite([a,b]).all() and a>0,'Frozen positive affine')
    result=a*np.asarray(raw,np.float64)+b
    require(np.isfinite(result).all(),'Finite frozen calibrated E')
    return result


def teacher_mean(t,w,e):
    require(t.shape==w.shape==e.shape and np.isfinite(t).all() and np.isfinite(w).all() and np.isfinite(e).all(),'Finite aligned three-family means')
    return (t+w+e)/3


def masked_objective(out,y,q,mask,role,pcc):
    require(role in ['G','D'] and mask.dtype==torch.bool and mask.shape==y.shape==out['fused'].shape,'Fixed role/common mask')
    count=int(mask.sum())
    require(count>0,'Nonempty fixed auxiliary support')
    # Selection precedes subtraction/squaring: invalid NaNs cannot poison gradients.
    pred=out['fused'][mask];target=y[mask]
    require(bool(torch.isfinite(pred).all() and torch.isfinite(target).all()),'Finite valid true targets/predictions')
    true_mse=(pred-target).square().mean();teacher_mse=None
    if role=='D':
        require(q is not None and q.shape==y.shape,'Only D consumes teacher values')
        soft=q[mask];require(bool(torch.isfinite(soft).all()),'Finite valid soft targets')
        teacher_mse=(pred-soft).square().mean()
    lp=pcc(out,y);aux=true_mse if role=='G' else .5*(true_mse+teacher_mse)
    loss=lp+.1*aux
    require(bool(torch.isfinite(loss)),'Finite complete original PCC plus fixed auxiliary')
    return loss,lp,true_mse,teacher_mse,count


class Auxiliary:
    """Flat perrecord q/mask; no extra RNG, window materialization or model forward."""
    def __init__(self,role,manifest,mean,std,device):
        self.role=role;self.segments=manifest['segments'];self.offset={r['record']:r for r in self.segments}
        rawmask=np.load(manifest['mask']['path'],mmap_mode='r',allow_pickle=False)
        require(rawmask.dtype==bool and rawmask.shape==(24297126,),'Complete teacher mask')
        self.mask=torch.from_numpy(rawmask.copy()).to(device)
        self.q=None
        if role=='D':
            raw=np.load(manifest['q']['path'],mmap_mode='r',allow_pickle=False)
            require(raw.dtype==np.float64 and raw.shape==rawmask.shape and np.isfinite(raw).all(),'Complete teacher q FP64')
            normalized=((np.asarray(raw)-float(mean))/float(std)).astype(np.float32)
            require(np.isfinite(normalized).all(),'Fixed original norm then FP32 q')
            self.q=torch.from_numpy(normalized).to(device)
    def batch(self,grid,perm,step):
        qs=[];masks=[]
        for idx in perm[step*8:min((step+1)*8,grid.windows)]:
            idx=int(idx);ri=bisect_right(grid.ends,idx);base=grid.ends[ri-1] if ri else 0
            row=grid.rows[ri];seg=self.offset[row['record']];a=seg['start']+(idx-base)*960
            require(seg['stop']-seg['start']==row['common_samples'] and a+1920<=seg['stop'],'Original batch record boundary')
            masks.append(self.mask[a:a+1920][None])
            if self.q is not None:qs.append(self.q[a:a+1920][None])
        return torch.stack(qs) if qs else None,torch.stack(masks)
