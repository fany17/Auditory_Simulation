"""Bounded admission-only pause; running workers and frozen code are untouched.

V02 explicitly amends only the three original W_INITIAL wall limits to 24h.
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
OUT=ROOT/'coordinator_admission_v02'
AMENDMENT=ROOT/'COORDINATOR_RUNTIME_LIMIT_AMENDMENT_V01.json'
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


def recovery_reason(cases,resource_failure=False,guard_expired=False):
    if resource_failure:return 'Verified resource boundary'
    if guard_expired:return 'Explicit guardian wall boundary'
    if any(x['failed'] for x in cases):return 'Actual worker failure'
    if any(x['live'] and x['age']>=x['cap']-120 for x in cases):return 'Applicable active-fit wall boundary'
    if all(not x['live'] for x in cases if x['is_W']):return 'All amended W fits finished normally'
    return None


def recovery_processes(plan,limits):
    uptime=time.clock_gettime(time.CLOCK_BOOTTIME);hz=os.sysconf('SC_CLK_TCK')
    cases=[];rss=0;resource_failure=False
    for case in plan['active']:
        proc=actual(case['process']['pid']);same=matches(case['process'],proc)
        need(same,'Worker identity missing/reused during recovery; retain supervision')
        ended=proc['state']=='Z';is_W=case['key'].startswith('W_INITIAL')
        failed=ended and proc['exit_code']!=0
        if ended and not failed:
            failed=not read(ROOT/'fits'/case['key']/'COMPLETED.json')['passed']
        if not ended:
            failed=(ROOT/f"FAILURE_{proc['pid']}.json").exists()
            for line in (Path('/proc')/str(proc['pid'])/'status').read_text().splitlines():
                if line.startswith('VmRSS:'):
                    one=int(line.split()[1])*1024;rss+=one
                    resource_failure|=one>limits['worker_RSS_bytes']
        cases.append(dict(key=case['key'],is_W=is_W,live=not ended,failed=failed,
            age=uptime-proc['startticks']/hz,cap=86400 if is_W else limits['fit_timeout_seconds']))
    resource_failure|=rss>limits['aggregate_RSS_bytes']
    return cases,resource_failure


def recovery_resources(plan,limits):
    resource_failure=False
    resource_failure|=shutil.disk_usage(ROOT).free<limits['SATA_reserve_bytes'] or dirbytes()>limits['root_bytes']
    if resource_failure:return True
    memory=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,memory.used,memory.total','--format=csv,noheader,nounits'],text=True,timeout=5)
    for line in memory.strip().splitlines():
        gpu,used,total=line.split(',');resource_failure|=(int(total)-int(used))*1024**2<limits['GPU_reserve_bytes']
    if resource_failure:return True
    clients=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader,nounits'],text=True,timeout=5)
    owned={x['process']['pid'] for x in plan['active']}
    resource_failure|=any(int(line.split(',')[1]) not in owned for line in clients.strip().splitlines())
    return resource_failure


def choose_recovery(cases,process_boundary,expired,resource_probe):
    reason=recovery_reason(cases,process_boundary,expired)
    note=dict(cases=cases,process_boundary=process_boundary,reason=reason)
    if reason is None:
        try:
            resource_boundary=resource_probe()
            if resource_boundary:reason='Verified resource boundary'
            note.update(resource_boundary=resource_boundary,reason=reason)
        except Exception as exc:note['resource_read_error']=repr(exc)
    return reason,note


def recovery_log(name,note):
    try:write(name,note)
    except OSError:pass


def resume(saved,plan,limits):
    # The original parent still enforces 12h in memory. An ordinary keeper
    # exception must not wake it while healthy amended-W work remains live.
    index=0
    while True:
        cur=actual(saved['pid'])
        if not matches(saved,cur) or cur['state'] in ('Z','X'):return False
        if cur['state'] not in ('T','t'):return False  # Human/external takeover wins.
        original_W_deadline=min(x['process']['startticks']/os.sysconf('SC_CLK_TCK')+86400-120 for x in plan['active'] if x['key'].startswith('W_INITIAL'))
        expired=time.clock_gettime(time.CLOCK_BOOTTIME)>=original_W_deadline
        try:
            cases,process_boundary=recovery_processes(plan,limits)
            reason,note=choose_recovery(cases,process_boundary,expired,lambda:recovery_resources(plan,limits))
        except Exception as exc:
            # A temporary metadata/driver failure is not a verified boundary.
            reason='Original-startticks amended W wall boundary' if expired else None
            note=dict(metadata_error=repr(exc),reason=reason)
        recovery_log(f'RECOVERY_{os.getpid()}_{index:05}.json',note);index+=1
        if reason:
            signal_same(saved,signal.SIGCONT);return True
        time.sleep(30)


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
            uptime=time.clock_gettime(time.CLOCK_BOOTTIME);hz=os.sysconf('SC_CLK_TCK')
            rows=[];rss=0
            for case in plan['active']:
                proc=actual(case['process']['pid'])
                need(matches(case['process'],proc),'Original worker PID identity')
                if proc['state']!='Z':
                    cap=24*3600 if case['key'].startswith('W_INITIAL') else p['limits']['fit_timeout_seconds']
                    need(uptime-proc['startticks']/hz < cap-120,'Return before explicitly amended W/original T active-fit deadline')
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
            clients=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader,nounits'],text=True,timeout=5)
            for line in clients.strip().splitlines():
                gpu,pid=line.split(',');need(gpu.strip() in p['GPUS'] and int(pid) in owned,'No unrelated GPU client during pause')
            gpu_memory=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,memory.used,memory.total','--format=csv,noheader,nounits'],text=True,timeout=5)
            for line in gpu_memory.strip().splitlines():
                gpu,used,total=line.split(',')
                if gpu.strip() in p['GPUS']:need((int(total)-int(used))*1024**2>=p['limits']['GPU_reserve_bytes'],'Original actual GPU headroom')
            snapshot=dict(sequence=count,elapsed_seconds=elapsed,active=rows,RSS_bytes=rss)
            # Periodic immutable metadata, no model losses/targets/predictions.
            write(f'SNAPSHOT_{count:05}.json',snapshot);count+=1
            if all(x['process']['state']=='Z' and x['completed'] for x in rows):
                reason='All original eight workers completed naturally';break
            need(elapsed<24*3600,'Explicit twenty-four-hour admission-pause bound')
            time.sleep(30)
        result=dict(passed=True,reason=reason,observations=count,worker_signals_sent=0,new_NN_calls=0,new_optimizer_updates=0)
    except BaseException as exc:
        result=dict(passed=False,error=repr(exc),worker_signals_sent=0)
        raise
    finally:
        did_resume=resume(parent,plan,p['limits']) if paused else False
        write('WATCH_EXIT.json',dict(result=result,resume_signal_sent=did_resume,supervisor_after=actual(parent['pid'])))


def launch():
    signal.signal(signal.SIGTERM,stop_on_signal);signal.signal(signal.SIGINT,stop_on_signal)
    amend=read(AMENDMENT)
    need(amend['W_INITIAL_timeout_seconds']==86400 and amend['other_fit_timeout_seconds']==43200 and amend['scientific_budget_changed'] is False,'Exact bounded wall amendment')
    need(read(ROOT/'coordinator_admission_v01/CONTROLLER_EXIT.json')['true_Popen_wait'] and (ROOT/'coordinator_admission_v01/OUTER_RESUME.json').exists(),'Original admission controller fully retired before successor')
    OUT.mkdir(exist_ok=False)
    digest=hashlib.sha256((ROOT/'PROTOCOL_V03.json').read_bytes()).hexdigest();need(digest==SHA,'Frozen protocol')
    p=read(ROOT/'PROTOCOL_V03.json')
    q=read(ROOT/'QUEUE_STATUS.json');parent=read(ROOT/'SUPERVISOR_PROCESS.json')
    need(len(q['active'])==8,'Current eight-worker wave')
    need(sum(x['key'].startswith('W_INITIAL') for x in q['active'])==3,'All three W initial fits active')
    need(sum(x['key'].startswith('T_PERSONAL') for x in q['active'])==5,'Other five active workers are independent T personal fits')
    need(not (ROOT/'SUPERVISOR_FAILURE.json').exists() and not (ROOT/'EXIT.json').exists(),'Original run healthy')
    for x in q['active']:need(matches(x['process'],actual(x['process']['pid'])),'Live original worker identity')
    write('PLAN.json',dict(protocol_sha256=SHA,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        supervisor=parent,active=q['active'],completed_before_pause=q['completed'],launch_monotonic=time.monotonic(),
        runtime_amendment_sha256=hashlib.sha256(AMENDMENT.read_bytes()).hexdigest(),
        action='Pause only new admissions until original eight finish; no worker pause/termination/recovery or scientific budget change; explicit W wall-bound amendment',
        observed_W_only_steps_per_second=[28.722921929885324,46.840457301043756,28.943867483192133],
        original_fit_timeout_hours=12,amended_W_initial_hours=24,pause_hours_bound=24,active_limit_margin_seconds=120))
    plan=read(OUT/'PLAN.json')
    child=None;started=time.monotonic()
    try:
        with (OUT/'WATCH.log').open('x') as log:
            child=subprocess.Popen([sys.executable,'-B',str(Path(__file__).resolve()),'--watch'],stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
            write('WATCH_PROCESS.json',actual(child.pid))
            try:code=child.wait(timeout=24*3600+60)
            except subprocess.TimeoutExpired:
                child.terminate()
                try:code=child.wait(timeout=10)
                except subprocess.TimeoutExpired:child.kill();code=child.wait()
        write('CONTROLLER_EXIT.json',dict(exit_code=code,true_Popen_wait=True,elapsed_seconds=time.monotonic()-started))
    finally:
        write('OUTER_RESUME.json',dict(resume_signal_sent=resume(parent,plan,p['limits']),supervisor=actual(parent['pid'])))
    return code


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--watch',action='store_true');parser.add_argument('--selftest',action='store_true');args=parser.parse_args()
    if args.selftest:
        fake=dict(pid=1,uid=1012,startticks=123)
        need(matches(fake,dict(fake,state='S')),'Identity positive control')
        for value in (None,dict(fake,pid=2),dict(fake,uid=1013),dict(fake,startticks=124)):
            need(not matches(fake,value),'Reject missing/reused identity')
        w=dict(is_W=True,live=True,failed=False,age=13*3600,cap=86400)
        t=dict(is_W=False,live=False,failed=False,age=13*3600,cap=43200)
        need(recovery_reason([w,t]) is None,'Healthy live W after original12h must not CONT')
        need(recovery_reason([dict(w,live=False),t]) is not None,'Completed W may CONT')
        need(recovery_reason([w,dict(t,live=True)]) is not None,'Original active T deadline enforced')
        need(recovery_reason([dict(w,age=86400),t]) is not None,'Amended W deadline enforced')
        need(recovery_reason([w,t],resource_failure=True) is not None,'Verified resource boundary may CONT')
        need(recovery_reason([w,t],guard_expired=True) is not None,'Bounded recovery responsibility')
        def driver_failure():raise subprocess.TimeoutExpired('synthetic nvidia query',5)
        need(choose_recovery([dict(w,age=86400),t],False,False,driver_failure)[0] is not None,'Known W deadline survives driver failure')
        need(choose_recovery([w,t],False,False,driver_failure)[0] is None,'Transient driver read failure does not CONT')
        saved_write=write
        def broken_log(*args):raise OSError('synthetic disk write error')
        write=broken_log
        recovery_log('unused',dict(reason=None));recovery_log('unused',dict(reason='known boundary'))
        write=saved_write
        print(json.dumps(dict(passed=True,identity_negative_cases=4,recovery_policy_cases=10,real_signals_sent=0,NN_calls=0,optimizer_updates=0)))
    elif args.watch:watch()
    else:sys.exit(launch())
