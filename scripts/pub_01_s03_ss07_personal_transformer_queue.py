"""D29 147-case frozen matrix, staged 2/4/8 resource admission, no retries."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

import pub_01_s03_ss07_personal_transformer_core as c
from pub_01_s03_ss07_personal_transformer_train import verify

PY = '/home/fanyu/auditory_simulation_m6a/pub_01/s03_strong_baselines_20261013/env01/bin/python'
GPU = ('GPU-be77d5f7-abf2-5e41-2a1c-9510e4a832d9','GPU-cd053687-ccd7-87d3-3f4c-a3beffadfcba')


def who(pid):
    fields=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()
    return dict(pid=pid,uid=Path(f'/proc/{pid}').stat().st_uid,startticks=int(fields[19]))


def devices():
    def rows(args):
        text=subprocess.check_output(['nvidia-smi',*args,'--format=csv,noheader,nounits'],text=True,timeout=10)
        return [[x.strip() for x in row.split(',')] for row in text.splitlines() if row.strip()]
    memory={u:(int(used),int(total)) for u,used,total in rows(['--query-gpu=uuid,memory.used,memory.total'])}
    clients={u:set() for u in GPU}
    for u,pid in rows(['--query-compute-apps=gpu_uuid,pid']):
        if u in clients:
            clients[u].add(int(pid))
    assert all(u in memory for u in GPU)
    return memory,clients


def registered(active):
    result={u:set() for u in GPU}
    for label,case in active.items():
        path=c.ROOT/f'workers/{label}_PROCESS.json'
        if path.exists():
            result[case['GPU']].add(c.read(path)['pid'])
    return result


def progressed(case):
    status=c.ROOT/f"fits/seed{case['seed']}/{case['subject']}/STATUS.json"
    return status.exists() and c.read(status).get('updates',0) >= 100


def launch(seed,subject,slot,gpu):
    label=f'{seed}_{subject}'
    assert not (c.ROOT/f'fits/seed{seed}/{subject}').exists()
    assert not (c.ROOT/f'workers/{label}_PROCESS.json').exists()
    env=os.environ|{'CUDA_VISIBLE_DEVICES':gpu,'OMP_NUM_THREADS':'4','OPENBLAS_NUM_THREADS':'4',
                    'MKL_NUM_THREADS':'4','PYTHONDONTWRITEBYTECODE':'1','TMPDIR':str(c.ROOT/'tmp')}
    argv=[PY,'-B',str(c.ROOT/'input/pub_01_s03_ss07_personal_transformer_worker.py'),
          '--seed',str(seed),'--subject',subject,'--slot',str(slot)]
    with (c.ROOT/f'supervisors/{label}.log').open('x') as log:
        process=subprocess.Popen(argv,env=env,start_new_session=True,stdin=subprocess.DEVNULL,
                                 stdout=log,stderr=subprocess.STDOUT,cwd=c.ROOT)
    record=dict(seed=seed,subject=subject,slot=slot,GPU=gpu,supervisor=who(process.pid),
                argv=argv,started=time.time())
    c.publish(c.ROOT/f'supervisors/{label}.json',record)
    return dict(record,popen=process)


def snapshot(stage,active,memory,clients,reason):
    c.publish(c.ROOT/f'CONCURRENCY_STAGE_{stage}.json',dict(stage=stage,reason=reason,
              active=[{k:v for k,v in a.items() if k!='popen'} for a in active.values()],
              GPU_memory_MiB=memory,actual_compute_PIDs={k:sorted(v) for k,v in clients.items()},
              time=time.time(),no_case_restart=True))


def main():
    p=verify()
    inv=c.read(c.ROOT/'INPUTS.json')
    c.inputs_unchanged(inv)
    c.need(sys.executable == PY, 'Original training interpreter')
    c.publish(c.ROOT/'FORMAL_LEASE.json',dict(process=c.identity(),protocol_sha256=c.sha(c.ROOT/'PROTOCOL_V01.json'),
              created=time.time(),automatic_retry=False))
    jobs=[(seed,subject) for subject in inv['subjects'] for seed in c.SEEDS]
    c.need(len(jobs)==len(set(jobs))==147, 'Original three-seed,49-person matrix')
    memory,clients=devices()
    c.need(all(not clients[g] and memory[g][1]-memory[g][0]>=8192 for g in GPU),'Free original GPUs at initial admission')
    snapshot(1,{},memory,clients,'Start one real formal case per GPU, then observe100 updates')
    stage,limit=1,2
    active,completed={},[]
    errors=[]
    while active or (jobs and not errors):
        for label,case in list(active.items()):
            code=case['popen'].poll()
            if code is not None:
                path=c.ROOT/f'workers/{label}_EXIT.json'
                receipt=c.read(path) if path.exists() else {}
                good=code==0 and receipt.get('returncode')==0 and receipt.get('complete') and receipt.get('actual_Popen_wait')
                if not good:
                    errors.append(dict(case=label,supervisor_returncode=code,worker_exit=receipt))
                else:
                    completed.append(label)
                del active[label]
        if errors:
            # Drain durable active supervisors; never kill a training worker or retry.
            c.update(c.ROOT/'QUEUE_STATUS.json',dict(stage='DRAIN_AFTER_FAILURE',errors=errors,
                     active=list(active),completed=len(completed),pending=len(jobs)))
        else:
            memory,clients=devices()
            known=registered(active)
            c.need(all(clients[g] <= known[g] for g in GPU), 'Unregistered GPU client; stop dispatch')
            if stage < 3 and len(active)==limit and all(progressed(a) for a in active.values()):
                stage+=1
                limit=4 if stage==2 else 8
                snapshot(stage,active,memory,clients,'All currently active cases exceeded100 actual formal updates')
            if jobs and len(active)<limit:
                occupied={g:sum(a['GPU']==g for a in active.values()) for g in GPU}
                per_gpu=limit//2
                options=[g for g in GPU if occupied[g]<per_gpu and memory[g][1]-memory[g][0]>=8192]
                if options:
                    gpu=min(options,key=lambda g:(occupied[g],memory[g][0],GPU.index(g)))
                    slot=next(i for i in range(8) if i not in {a['slot'] for a in active.values()})
                    seed,subject=jobs.pop(0)
                    active[f'{seed}_{subject}']=launch(seed,subject,slot,gpu)
            c.update(c.ROOT/'QUEUE_STATUS.json',dict(stage=stage,worker_limit=limit,active=list(active),
                     completed=len(completed),pending=len(jobs),errors=errors,time=time.time()))
        if active or (jobs and not errors):
            time.sleep(3)
    c.need(not errors and len(completed)==147 and not jobs,'All147 actual formal exits must succeed')
    c.publish(c.ROOT/'TRAINING_COMPLETED.json',dict(passed=True,cases=completed,fit_count=147,
              process=c.identity(),protocol_sha256=c.sha(c.ROOT/'PROTOCOL_V01.json'),time=time.time()))
    subprocess.run([PY,'-B',str(c.ROOT/'input/pub_01_s03_ss07_personal_transformer_report.py')],check=True,
                   env=os.environ|{'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'4','OPENBLAS_NUM_THREADS':'4','MKL_NUM_THREADS':'4',
                                   'MPLCONFIGDIR':str(c.ROOT/'tmp/matplotlib')})
    c.publish(c.ROOT/'COMPLETED.json',dict(passed=True,fit_count=147,process=c.identity(),
              protocol_sha256=c.sha(c.ROOT/'PROTOCOL_V01.json'),report_summary_sha256=c.sha(c.ROOT/'report01/SUMMARY.json')))


if __name__=='__main__':
    try:
        main()
    except BaseException as exc:
        c.publish(c.ROOT/'QUEUE_FAILURE.json',dict(error=str(exc),traceback=traceback.format_exc(),
                  process=c.identity(),automatic_retry=False,active_workers_not_signalled=True))
        raise
