"""Run the single independent D37 audit only after the true completed worker."""
import json,hashlib,os,resource,signal,subprocess,time,traceback
from pathlib import Path
ROOT=Path("/sata5/fanyu/auditory_simulation_m6a/pub_01/s03_residual_probe_20261203")
PYTHON="/home/fanyu/auditory_simulation_m6a/pub_01/s03_strong_baselines_20261013/env01/bin/python"
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,x):
 with Path(p).open("x") as f:json.dump(x,f,indent=2,allow_nan=False);f.write("\n")
def ident(pid):
 p=Path("/proc")/str(pid);s=(p/"stat").read_text();v=s[s.rindex(")")+2:].split()
 return dict(PID=pid,UID=p.stat().st_uid,startticks=int(v[19]))
def main():
 done=read(ROOT/"COMPLETED.json");ex=read(ROOT/"EXIT.json");plan=read(ROOT/"COORDINATOR_AUDIT_PLAN_V01.json")
 assert done["passed"] and ex["true_Popen_wait"] and ex["exit_code"]==0 and read(ROOT/"SUPERVISOR_EXIT.json")["passed"]
 assert not (ROOT/"coordinator_audit_v01").exists() and not (ROOT/"COORDINATOR_AUDIT_V01_PROCESS.json").exists()
 assert sha(ROOT/"COORDINATOR_AUDIT_V01.py")==plan["audit_source_sha256"]
 assert sha(ROOT/"COORDINATOR_AUDIT_CORE.py")==plan["audit_core_sha256"]
 assert sha(ROOT/"PROTOCOL_V01.json")==plan["protocol_sha256"]==done["protocol_sha256"]
 start=time.monotonic()
 with (ROOT/"COORDINATOR_AUDIT_V01.log").open("xb") as log:
  child=subprocess.Popen([PYTHON,"-B",str(ROOT/"COORDINATOR_AUDIT_V01.py")],stdout=log,stderr=subprocess.STDOUT)
  identity=ident(child.pid)
  write(ROOT/"COORDINATOR_AUDIT_V01_PROCESS.json",dict(**identity,supervisor=ident(os.getpid()),supervisor_source_sha256=sha(__file__),audit_source_sha256=plan["audit_source_sha256"]))
  def interrupt(s,f):raise RuntimeError("Audit supervisor signal "+str(s))
  signal.signal(signal.SIGTERM,interrupt);signal.signal(signal.SIGINT,interrupt)
  error=None
  try:
   while child.poll() is None:
    try:
     status=(Path("/proc")/str(child.pid)/"status").read_text();rss=int(next(x.split()[1] for x in status.splitlines() if x.startswith("VmRSS:")))*1024
    except (FileNotFoundError,StopIteration):child.poll();continue
    if rss>plan["RSS_cap_bytes"] or time.monotonic()-start>plan["wall_cap_seconds"]:raise RuntimeError("Audit frozen memory/wall boundary")
    time.sleep(.5)
   code=child.wait()
  except BaseException:
   error=traceback.format_exc()
   if child.poll() is None:child.terminate()
   try:code=child.wait(timeout=30)
   except subprocess.TimeoutExpired:child.kill();code=child.wait()
  record=dict(**identity,exit_code=code,true_Popen_wait=True,wall_seconds=time.monotonic()-start,error=error,audit_source_sha256=plan["audit_source_sha256"])
  write(ROOT/"COORDINATOR_AUDIT_V01_EXIT.json",record);print(json.dumps(record),flush=True)
  assert code==0 and error is None,record
  result=read(ROOT/"coordinator_audit_v01/COMPLETED.json");assert result["passed"];print(json.dumps(result),flush=True)
if __name__=="__main__":main()
