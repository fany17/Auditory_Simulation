"""Bounded admission-only pause; running workers and frozen code are untouched.

Two Python processes independently resume the original supervisor in finally.
The original parent retains its Popen objects and performs the real child wait.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

ROOT=Path('/sata5/fanyu/auditory_simulation_m6a/pub_01/s03_source_held_reliability_20261130')
OUT=ROOT/'coordinator_admission_v01'
SHA='504c963102480c46e73369b08b62810ac9cf71b8f31b3e95d427d5f684a804c2'


def need(ok,why):
    if not ok:raise RuntimeError(why)


def read(p):return json.loads(Path(p).read_text())


def write(name,value):
    with (OUT/name).open('x') as f:json.dump(value,f,indent=2);f.write('\n');f.flush();os.fsync(f.fileno())


def actual(pid):
    p=Path('/proc')/str(pid)
    try:
        s=p.joinpath('stat').read_text().rsplit(')',1)[1].split()
        return dict(pid=pid,uid=p.stat().st_uid,startticks=int(s[19]),state=s[0],exit_code=int(s[49]))
    except FileNotFoundError:return None


def matches(saved,current):
    return current is not None and all(saved[k]==current[k] for k in ('pid','uid','startticks'))


def signal_same(saved,sig):
    cur=actual(saved['pid'])
    need(matches(saved,cur),'Refuse to signal missing or reused PID')
    os.kill(saved['pid'],sig)


def resume(saved):
    cur=actual(saved['pid'])
    if matches(saved,cur) and cur['state'] not in ('Z','X'):
        os.kill(saved['pid'],signal.SIGCONT)
        return True
    return False


def dirbytes():
    total=0
    for p in ROOT.rglob('*'):
        try:
            if p.is_file():total+=p.stat().st_size
        except FileNotFoundError:pass
    return total


def stop_on_signal(signum,frame):raise RuntimeError('Controller interrupted by signal '+str(signum))


def watch():
    plan=read(OUT/'PLAN.json');parent=plan['supervisor'];p=read(ROOT/'PROTOCOL_V03.json')
    signal.signal(signal.SIGTERM,stop_on_signal);signal.signal(signal.SIGINT,stop_on_signal)
    before=actual(parent['pid']);need(matches(parent,before) and before['state'] not in ('T','t','Z','X'),'Original parent must be running')
    paused=False;result=None
    try:
        signal_same(parent,signal.SIGSTOP);paused=True
        deadline=time.monotonic()+3
        while actual(parent['pid'])['state'] not in ('T','t') and time.monotonic()<deadline:time.sleep(.02)
        need(actual(parent['pid'])['state'] in ('T','t'),'Actual admission parent stopped')
        q=read(ROOT/'QUEUE_STATUS.json')
        need({x['key']:x['process']['pid'] for x in q['active']}=={x['key']:x['process']['pid'] for x in plan['active']},'No admission race')
        write('PAUSED.json',dict(supervisor=actual(parent['pid']),active=plan['active'],worker_signals_sent=0))
        reason='';observations=[];count=0
        while True:
            need(matches(parent,actual(parent['pid'])),'Original parent identity retained')
            need(actual(parent['pid'])['state'] in ('T','t'),'No competing admission controller')
            elapsed=time.monotonic()-plan['launch_monotonic']
            uptime=float(Path('/proc/uptime').read_text().split()[0]);hz=os.sysconf('SC_CLK_TCK')
            rows=[];rss=0
            for case in plan['active']:
                proc=actual(case['process']['pid'])
                need(matches(case['process'],proc),'Original worker PID identity')
                need(uptime-proc['startticks']/hz < p['limits']['fit_timeout_seconds']-120,'Return to original parent before any original fit deadline')
                st=read(ROOT/'fits'/case['key']/'STATUS.json');done=ROOT/'fits'/case['key']/'COMPLETED.json'
                if proc['state']=='Z':
                    need(proc['exit_code']==0 and done.exists() and read(done)['passed'],'Existing worker must have genuinely succeeded')
                else:
                    need(not (ROOT/f"FAILURE_{proc['pid']}.json").exists(),'Worker error')
                    for line in (Path('/proc')/str(proc['pid'])/'status').read_text().splitlines():
                        if line.startswith('VmRSS:'):
                            worker_rss=int(line.split()[1])*1024
                            need(worker_rss<=p['limits']['worker_RSS_bytes'],'Original individual RSS bound')
                            rss+=worker_rss
                rows.append(dict(key=case['key'],process=proc,updates=st['updates'],epoch=st['epoch'],completed=done.exists()))
            need(rss<=p['limits']['aggregate_RSS_bytes'],'Original aggregate RSS bound')
            need(shutil.disk_usage(ROOT).free>=p['limits']['SATA_reserve_bytes'] and dirbytes()<=p['limits']['root_bytes'],'Original disk bounds')
            owned={x['process']['pid'] for x in plan['active']}
            clients=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader,nounits'],text=True)
            for line in clients.strip().splitlines():
                gpu,pid=line.split(',');need(gpu.strip() in p['GPUS'] and int(pid) in owned,'No unrelated GPU client during pause')
            gpu_memory=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,memory.used,memory.total','--format=csv,noheader,nounits'],text=True)
            for line in gpu_memory.strip().splitlines():
                gpu,used,total=line.split(',')
                if gpu.strip() in p['GPUS']:need((int(total)-int(used))*1024**2>=p['limits']['GPU_reserve_bytes'],'Original actual GPU headroom')
            snapshot=dict(sequence=count,elapsed_seconds=elapsed,active=rows,RSS_bytes=rss)
            # Periodic immutable metadata, no model losses/targets/predictions.
            write(f'SNAPSHOT_{count:05}.json',snapshot);count+=1
            if all(x['process']['state']=='Z' and x['completed'] for x in rows):
                reason='All original eight workers completed naturally';break
            need(elapsed<10*3600,'Ten-hour admission-pause bound')
            time.sleep(30)
        result=dict(passed=True,reason=reason,observations=count,worker_signals_sent=0,new_NN_calls=0,new_optimizer_updates=0)
    except BaseException as exc:
        result=dict(passed=False,error=repr(exc),worker_signals_sent=0)
        raise
    finally:
        did_resume=resume(parent) if paused else False
        write('WATCH_EXIT.json',dict(result=result,resume_signal_sent=did_resume,supervisor_after=actual(parent['pid'])))


def launch():
    signal.signal(signal.SIGTERM,stop_on_signal);signal.signal(signal.SIGINT,stop_on_signal)
    OUT.mkdir(exist_ok=False)
    digest=hashlib.sha256((ROOT/'PROTOCOL_V03.json').read_bytes()).hexdigest();need(digest==SHA,'Frozen protocol')
    q=read(ROOT/'QUEUE_STATUS.json');parent=read(ROOT/'SUPERVISOR_PROCESS.json')
    need(len(q['active'])==8,'Current eight-worker wave')
    need(sum(x['key'].startswith('W_INITIAL') for x in q['active'])==3,'All three W initial fits active')
    need(sum(x['key'].startswith('T_PERSONAL') for x in q['active'])==5,'Other five active workers are independent T personal fits')
    need(not (ROOT/'SUPERVISOR_FAILURE.json').exists() and not (ROOT/'EXIT.json').exists(),'Original run healthy')
    for x in q['active']:need(matches(x['process'],actual(x['process']['pid'])),'Live original worker identity')
    write('PLAN.json',dict(protocol_sha256=SHA,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        supervisor=parent,active=q['active'],completed_before_pause=q['completed'],launch_monotonic=time.monotonic(),
        action='Pause only new admissions until original eight finish; no worker pause, termination, recovery or budget change',
        projected_W_hours_before=[23.362459230231636,25.13269848390783,23.50798288548064],
        original_fit_timeout_hours=12,pause_hours_bound=10,original_limit_margin_seconds=120))
    child=None;started=time.monotonic()
    try:
        with (OUT/'WATCH.log').open('x') as log:
            child=subprocess.Popen([sys.executable,'-B',str(Path(__file__).resolve()),'--watch'],stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
            write('WATCH_PROCESS.json',actual(child.pid))
            try:code=child.wait(timeout=10*3600+60)
            except subprocess.TimeoutExpired:
                child.terminate()
                try:code=child.wait(timeout=10)
                except subprocess.TimeoutExpired:child.kill();code=child.wait()
        write('CONTROLLER_EXIT.json',dict(exit_code=code,true_Popen_wait=True,elapsed_seconds=time.monotonic()-started))
    finally:
        write('OUTER_RESUME.json',dict(resume_signal_sent=resume(parent),supervisor=actual(parent['pid'])))
    return code


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--watch',action='store_true');parser.add_argument('--selftest',action='store_true');args=parser.parse_args()
    if args.selftest:
        fake=dict(pid=1,uid=1012,startticks=123)
        need(matches(fake,dict(fake,state='S')),'Identity positive control')
        for value in (None,dict(fake,pid=2),dict(fake,uid=1013),dict(fake,startticks=124)):
            need(not matches(fake,value),'Reject missing/reused identity')
        print(json.dumps(dict(passed=True,real_signals_sent=0,NN_calls=0,optimizer_updates=0)))
    elif args.watch:watch()
    else:sys.exit(launch())
