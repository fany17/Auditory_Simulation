"""D45 CPU synthetic controls only: no real records, learned NN or optimizer steps."""
import json,os,time
from pathlib import Path
import numpy as np
import torch
import pub_01_s03_ss07_personal_long_window as d
import pub_01_s03_ss07_personal_long_window_core as c

class Coordinates(torch.nn.Module):
    def forward(self,x):
        y=x[:,:1,:]
        return dict(fused=y,local=y+1,context=y+2,gate=torch.zeros_like(y))

def run():
    p=d.prepared();begin=time.monotonic();folder=d.ROOT/'synthetic_v01';folder.mkdir();checks=[]
    rows=[dict(common_samples=4000),dict(common_samples=6000)]
    grid=c.Grid(rows);expected=[(0,0),(0,960),(0,1920),(1,0),(1,960),(1,1920),(1,2880),(1,3840)]
    d.need(grid.windows==8 and grid.batches==1 and grid.locate(range(8))==expected,'Hand-enumerated own record grid')
    for seed in d.SEEDS:
        a=grid.permutation(seed,'sub-001',0);b=grid.permutation(seed,'sub-001',0)
        d.need(np.array_equal(a,b) and np.array_equal(np.sort(a),np.arange(8)),'Full no-replacement queue-independent permutation')
        d.need(c.stream_seed(seed,'sub-001',0)==c.stream_seed(seed,'sub-001',0) and c.stream_seed(seed,'sub-001',0)!=c.stream_seed(seed,'sub-002',0),'Stable actual subject dropout stream')
    checks.append('actual subject/grid/record boundary/permutation/dropout identity')
    best,epoch,stale=.2,-1,0;updates=0
    for i,value in enumerate([.2,.19,.2,.18,.2]):best,epoch,stale,improved=c.choose(best,epoch,stale,value,i);updates+=1
    d.need((best,epoch,stale,updates)==(.2,-1,5,5),'Exact -1 tie protection and5 complete non-improving rounds')
    best,epoch,stale,improved=c.choose(best,epoch,stale,.21,5);d.need(improved and (epoch,stale)==(5,0),'Strict improvement resets patience')
    checks.append('minus1/earliest tie/pat5/end-of-executed-epoch')
    for n in [1920,1921,4000,6000]:
        x=torch.arange(n,dtype=torch.float64)[None,:];actual,gate=c.data.deploy(Coordinates(),x,1)
        for i in range(3):d.need(np.array_equal(actual[i,0],np.arange(n,dtype=np.float64)+i),'Original exact true-tail no overwrite/padding')
    checks.append('true-tail/full prefix/three-head coordinates with float64 toy reference')
    n=4000;record='synthetic_record_B';row=dict(record=record,subject='sub-001',story='synthetic',source_family='synthetic',common_samples=n)
    masks=[dict(record=record,start=0,samples=3839,eligible=True)]
    wave=np.stack([np.arange(n,dtype=np.float64)*k for k in [1,2,3]]);target=2*np.arange(n,dtype=np.float64)+1
    cache=folder/'OLD_CACHE.npz'
    with cache.open('xb') as f:np.savez(f,p000=np.zeros_like(wave),p001=wave)
    affine=folder/'FROZEN_AFFINE.npz'
    with affine.open('xb') as f:np.savez(f,a=np.float64(2),b=np.float64(1))
    ref={h:dict(blocks=[dict(start=0,record=record,r=1.,MSE=float(mse))]) for h,mse in zip(c.HEADS,[4918401,1,4910721])}
    old=folder/'OLD_METRICS.json';old.write_text(json.dumps(dict(envelope=ref)))
    fixed=folder/'OLD_FIXED.json';fixed.write_text(json.dumps(dict(blocks=[dict(start=0,record=record,r=1.,MSE=0.)])))
    inherit=dict(cache=dict(path=str(cache)),affine=dict(path=str(affine)),record_keys={record:'p001'},selected_metrics_path=str(old),calibrated_metrics_path=str(fixed))
    settings=dict(inherit={'1024':inherit},baseline_block_absolute_tolerance=1e-12)
    recovered,metrics,coef,diff=c.baseline(1024,'sub-001',row,target,masks,settings);d.need(np.array_equal(recovered,wave),'Actual record key not cohort position')
    inherit['record_keys'][record]='p000'
    try:c.baseline(1024,'sub-001',row,target,masks,settings)
    except RuntimeError:pass
    else:raise RuntimeError('Wrong cache/subject key must fail full bridge')
    checks.append('hand-derived3839point raw/fixed MSE/Pearson; wrong record cache rejected')
    b0=c.atomic_bank(folder/'BEST_BANK_0.npz',wave);old_hash=d.sha(folder/b0['name'])
    d.atomic_torch(folder/'CURRENT.pt',dict(best_cache=b0,epoch=-1,next_step=0,updates=0))
    b1=c.atomic_bank(folder/'BEST_BANK_1.npz',wave+10)
    # Before newCURRENT commit, oldCURRENT must still point to untouched old bank.
    state=torch.load(folder/'CURRENT.pt',map_location='cpu',weights_only=True)
    d.need(state['best_cache']['sha256']==old_hash==d.sha(folder/b0['name']),'Atomic bank write preserves previous committed reference')
    d.atomic_torch(folder/'CURRENT.pt',dict(best_cache=b1,epoch=0,next_step=1,updates=1))
    d.need(torch.load(folder/'CURRENT.pt',map_location='cpu',weights_only=True)['best_cache']==b1,'NewCURRENT atomically references complete other bank')
    copy=folder/'EXACT_COPY.pt';d.atomic_copy(folder/'CURRENT.pt',copy);d.need(d.sha(copy)==d.sha(folder/'CURRENT.pt'),'Fallback byte copy preserves original identity')
    checks.append('two-bank/current atomic reference boundary/fsync-replace and exact copy')
    d.need(p['updates_cap']==139923 and p['train_windows_cap']==1102815 and p['train_points_cap']==2117404800,'Frozen full matrix caps')
    d.write(d.ROOT/'SYNTHETIC_COMPLETED.json',dict(passed=True,protocol_sha256=d.sha(d.PROTOCOL),source_sha256=d.sha(__file__),checks=checks,baseline_handcheck_max_abs=max(v for x in diff.values() for v in x.values()),
        real_signals_read=0,real_NN_calls=0,optimizer_updates=0,real_calibration_fits=0,CUDA_visible=os.environ.get('CUDA_VISIBLE_DEVICES'),wall_seconds=time.monotonic()-begin))
    print(json.dumps(d.read(d.ROOT/'SYNTHETIC_COMPLETED.json')))
if __name__=='__main__':run()
