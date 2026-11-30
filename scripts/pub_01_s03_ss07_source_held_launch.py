"""D33 stdlib outer supervisor, recording the actual Popen.wait result."""
import subprocess
import sys
import time
from pathlib import Path

import pub_01_s03_ss07_source_held as d


if __name__=='__main__':
    d.frozen();started=time.monotonic()
    d.write(d.ROOT/'LAUNCHER_STARTED.json',dict(process=d.identity(),source_sha256=d.sha(__file__)))
    with (d.ROOT/'SUPERVISOR.log').open('x') as stream:
        child=subprocess.Popen([str(d.PYTHON),'-B',str(Path(d.__file__).resolve()),'supervise'],
            stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT)
        d.write(d.ROOT/'SUPERVISOR_PROCESS.json',d.identity(child.pid))
        code=child.wait()
    d.write(d.ROOT/'SUPERVISOR_EXIT.json',dict(exit_code=code,true_Popen_wait=True,
        child=d.read(d.ROOT/'SUPERVISOR_PROCESS.json'),elapsed_seconds=time.monotonic()-started))
    sys.exit(code)
