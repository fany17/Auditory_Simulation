"""Resource-only D29 affinity enforcement; no signals or scientific-source edits."""
import hashlib
import json
import os
from pathlib import Path
import time

ROOT=Path('/sata5/fanyu/auditory_simulation_m6a/pub_01/s03_personal_transformer_control_20261118')


def read_fd(fd,name):
    with os.fdopen(os.open(name,os.O_RDONLY|os.O_CLOEXEC,dir_fd=fd),'rb') as f:
        return f.read()


def who(fd):
    raw=read_fd(fd,'stat');prefix,tail=raw.rsplit(b')',1);f=tail.split()
    return dict(pid=int(prefix.split(b' ',1)[0]),uid=os.fstat(fd).st_uid,
                startticks=int(f[19]),state=f[0].decode())


def publish(path,value):
    with path.open('x') as f:
        json.dump(value,f,indent=2);f.write('\n');f.flush();os.fsync(f.fileno())


def alive(record):
    try:
        fd=os.open(f"/proc/{record['pid']}",os.O_RDONLY|os.O_DIRECTORY|os.O_CLOEXEC)
        try:
            s=who(fd)
            return all(s[k]==record[k] for k in ('pid','uid','startticks')) and s['state'] not in ('Z','X')
        finally:os.close(fd)
    except (FileNotFoundError,ProcessLookupError):return False


def enforce(record,cpus,log):
    fd=os.open(f"/proc/{record['pid']}",os.O_RDONLY|os.O_DIRECTORY|os.O_CLOEXEC)
    count=0
    try:
        s=who(fd)
        if not all(s[k]==record[k] for k in ('pid','uid','startticks')) or s['state'] in ('Z','X'):
            return 0,False
        argv=[os.fsdecode(x) for x in read_fd(fd,'cmdline').split(b'\0') if x]
        if argv!=record['argv']:
            return 0,True  # The gated wrapper may not have exec'd the registered trainer yet.
        tasks=os.open('task',os.O_RDONLY|os.O_DIRECTORY|os.O_CLOEXEC,dir_fd=fd)
        try:
            for tid in os.listdir(tasks):
                tfd=None
                try:
                    tfd=os.open(tid,os.O_RDONLY|os.O_DIRECTORY|os.O_CLOEXEC,dir_fd=tasks)
                    t=who(tfd)
                    status=dict(line.split(':',1) for line in read_fd(tfd,'status').decode().splitlines() if ':' in line)
                    assert int(status['Tgid'])==record['pid'] and t['uid']==record['uid'] and t['pid']==int(tid)
                    before=os.sched_getaffinity(int(tid))
                    if before!=set(cpus):
                        assert who(tfd)['startticks']==t['startticks']
                        os.sched_setaffinity(int(tid),cpus)
                        assert os.sched_getaffinity(int(tid))==set(cpus)
                        log.write(json.dumps(dict(UTC=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
                                  worker={k:record[k] for k in ('pid','uid','startticks','slot')},thread=t,
                                  previous_allowed_CPU_count=len(before),previous_allowed_CPUs=sorted(before),
                                  new_allowed_CPUs=cpus,actual_updates_status_not_reset=True))+'\n')
                        log.flush();count+=1
                except (FileNotFoundError,ProcessLookupError):
                    pass
                finally:
                    if tfd is not None:os.close(tfd)
        finally:os.close(tasks)
        return count,True
    finally:os.close(fd)


def main():
    started=time.monotonic();cpu_started=time.process_time();changes=0
    p=json.loads((ROOT/'PROTOCOL_V01.json').read_text());pool=p['resources']['CPU_affinity_pool']
    identity_path=Path('/proc/self/stat');fields=identity_path.read_text().rsplit(')',1)[1].split()
    me=dict(pid=os.getpid(),uid=os.getuid(),startticks=int(fields[19]))
    source=Path(__file__)
    publish(ROOT/'AFFINITY_ENFORCER_STARTED.json',dict(process=me,source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
            protocol_sha256=hashlib.sha256((ROOT/'PROTOCOL_V01.json').read_bytes()).hexdigest(),
            UTC=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),scope='Only registered trainer threads, UID/startticks/argv/Tgid checked',
            prior_full_thread_affinity_not_claimed=True,signals_sent=0,scientific_source_changes=0))
    try:
        with (ROOT/'AFFINITY_CHANGES.jsonl').open('x') as log:
            while True:
                living=0
                for path in sorted((ROOT/'workers').glob('*_PROCESS.json')):
                    try:
                        r=json.loads(path.read_text())
                    except json.JSONDecodeError:continue
                    try:
                        count,live=enforce(r,pool[r['slot']*4:r['slot']*4+4],log)
                        changes+=count;living+=int(live)
                    except (FileNotFoundError,ProcessLookupError):pass
                lease=json.loads((ROOT/'FORMAL_LEASE.json').read_text())['process']
                if living==0 and not alive(lease):break
                time.sleep(2)
        publish(ROOT/'AFFINITY_ENFORCER_COMPLETED.json',dict(process=me,thread_corrections=changes,
                CPU_seconds=time.process_time()-cpu_started,wall_seconds=time.monotonic()-started,
                signals_sent=0,actual_NN_windows=0,optimizer_updates=0,scientific_source_changes=0))
    except BaseException as exc:
        publish(ROOT/'AFFINITY_ENFORCER_FAILURE.json',dict(process=me,error=str(exc),thread_corrections=changes,
                CPU_seconds=time.process_time()-cpu_started,wall_seconds=time.monotonic()-started,
                training_workers_not_signalled=True,automatic_retry=False))
        raise


if __name__=='__main__':main()
