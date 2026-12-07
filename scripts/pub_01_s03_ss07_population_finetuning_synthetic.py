"""D43 pure scheduler, cursor, atomic checkpoint, RNG and record-index checks; zero real EEG/NN/updates."""
import copy
import json
from pathlib import Path
import sys
import time
import resource
import torch

import pub_01_s03_ss07_population_finetuning as d
sys.path.insert(0,str(d.OLD/'input_v04'))
import pub_01_s03_ss07_seawave_seen_data as data
import pub_01_s03_ss07_seawave_seen_model as m
import pub_01_s03_ss07_seawave_seen_train as saved


def equivalent(a,b):
    if isinstance(a,torch.Tensor):return isinstance(b,torch.Tensor) and torch.equal(a,b)
    if isinstance(a,dict):return a.keys()==b.keys() and all(equivalent(a[k],b[k]) for k in a)
    if isinstance(a,(tuple,list)):return len(a)==len(b) and all(equivalent(x,y) for x,y in zip(a,b))
    return a==b


def main():
    start=time.monotonic();cpu=time.process_time();os_p=d.verify(d.read(d.ROOT/'PREPARED_V02.json'))
    torch.set_num_threads(4);torch.manual_seed(29)
    settings=os_p['settings'];n=os_p['geometry']['windows'];batches=os_p['geometry']['updates']
    param=torch.nn.Parameter(torch.zeros(1));opt=torch.optim.AdamW([param],lr=1e-5,weight_decay=.01)
    sched=m.scheduler(opt,settings,n);sched.step()
    d.need(len(sched.batch_increments)==501681 and sched.batch_increments[0]==0 and sched.batch_increments[-1]==1,'Entire actual increment table')
    points=[]
    # Two full real-size scheduler epochs, no optimizer.step or network computation.
    for epoch in range(2):
        if epoch:sched.step()
        for step in range(batches):
            if step in [0,batches-2,batches-1]:
                snap=copy.deepcopy(m.scheduler_state(sched));opt2=torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))],lr=1e-5,weight_decay=.01)
                s2=m.scheduler(opt2,settings,n);opt2.load_state_dict(copy.deepcopy(opt.state_dict()));m.restore_scheduler(s2,snap)
                sched.batch_step();s2.batch_step()
                d.need(equivalent(m.scheduler_state(sched),m.scheduler_state(s2)) and equivalent(opt.param_groups[0]['lr'],opt2.param_groups[0]['lr']) and opt.param_groups[0]['weight_decay']==opt2.param_groups[0]['weight_decay'],'Exact next scheduler after restore including tail')
                points.append(dict(epoch=epoch,step=step,lr=opt.param_groups[0]['lr'],wd=opt.param_groups[0]['weight_decay']))
            else:sched.batch_step()
    # Same serialized cursor/RNG/Adam/scheduler structure; no optimizer update.
    folder=d.ROOT/'synthetic_v02';folder.mkdir();path=folder/'CURRENT.pt'
    payload=dict(model={'parameter':param.detach().clone()},optimizer=opt.state_dict(),scheduler=m.scheduler_state(sched),
        rng=saved.snapshot_rng('cpu'),epoch=2,last_completed_epoch=1,next_step=0,updates=2*batches,history=[0,1])
    saved.atomic_torch(path,payload);loaded=torch.load(path,map_location='cpu',weights_only=True)
    d.need(equivalent(payload,loaded),'Atomic save/load all state values')
    expected=torch.rand(7);saved.restore_rng(loaded['rng'],'cpu');actual=torch.rand(7)
    d.need(torch.equal(expected,actual),'Exact next CPU RNG sequence')
    d.need(loaded['epoch']==len(loaded['history']) and loaded['last_completed_epoch']==loaded['epoch']-1 and loaded['updates']==loaded['epoch']*batches+loaded['next_step'],'Final next-epoch cursor and completed history')
    d.need(not list(folder.glob('*.tmp')),'Same atomic writer left no partial tmp')
    class FakeSignals:
        torch=torch
        def on_device(self,row):
            n=row['common_samples'];base=row['i']*10000
            x=torch.arange(n,dtype=torch.float32)[None,:].expand(64,-1)+base
            y=torch.arange(n,dtype=torch.float32)[None,:]+base
            return x,y
    rows=[dict(common_samples=530,i=0),dict(common_samples=550,i=1)]
    grid=data.Windows(rows,FakeSignals(),settings);d.need(grid.windows==11 and grid.batches==2,'Synthetic unequal record windows')
    for step in [0,1]:
        x,y=grid.batch(step);expected=[]
        for row in rows:
            for a in range(0,row['common_samples']-511,6):expected.append(torch.arange(a,a+512,dtype=torch.float32)+row['i']*10000)
        expected=torch.stack(expected[step*8:min((step+1)*8,len(expected))])
        d.need(torch.equal(y[:,0,:],expected) and torch.equal(x[:,0,:],expected),'Real Windows primitive across record and tail')
    d.need(grid.batch(1)[0].shape[0]==3,'Original partial tail not dropped')
    inv=d.read(d.OLD/'INVENTORY.json');r=inv['phase_records']['train'];windows=sum((x['common_samples']-512)//6+1 for x in r)
    d.need(windows==n and windows%8==1,'Metadata-only actual tail1')
    result=dict(passed=True,python_version=sys.version,torch_version=str(torch.__version__),numpy_version=str(data.np.__version__),source_sha256=d.sha(__file__),prepared_sha256=d.sha(d.ROOT/'PREPARED_V02.json'),
        full_scheduler_increment_count=501681,scheduler_batch_steps=2*batches,restore_next_points=points,
        atomic_checkpoint_bytes=path.stat().st_size,atomic_checkpoint_sha256=d.sha(path),
        cursor_and_RNG_exact=True,real_Windows_cross_record_and_tail=True,metadata_actual_tail=1,
        real_arrays_read=0,real_NN_calls=0,real_optimizer_updates=0,synthetic_optimizer_updates=0,
        wall_seconds=time.monotonic()-start,CPU_seconds=time.process_time()-cpu,RSS=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
    d.write(d.ROOT/'SYNTHETIC_V02_COMPLETED.json',result);print(json.dumps(result))
if __name__=='__main__':main()
