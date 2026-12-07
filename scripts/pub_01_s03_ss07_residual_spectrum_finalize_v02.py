"""Seal completed D36 tables after V01 duplicate-close EXIT1, zero cache/FFT.

Preserves original source, COMPLETED, FAILURE and EXIT1. Never reclassifies that
process as exit0. A new actual process checks table coverage/schema and seals SHA.
"""
import argparse
import csv
import json
import io
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import pub_01_s03_ss07_residual_spectrum as d
OUT=d.ROOT/'finalize_v02'


def idempotent_close(handles):
    # Correction retained here only; original frozen scientific writer unchanged.
    for f in handles:
        if not f.closed:f.flush();f.close()


def synthetic():
    a=io.TextIOWrapper(io.BytesIO(),encoding='utf-8');a.write('scalar,1\n');idempotent_close([a]);idempotent_close([a]);assert a.closed
    old=io.TextIOWrapper(io.BytesIO(),encoding='utf-8');old.close();caught=False
    try:old.flush()
    except ValueError:caught=True
    assert caught
    d.write(d.ROOT/'FINALIZER_IO_SYNTHETIC_V02.json',dict(passed=True,new_close_idempotent=True,original_double_flush_failure_reproduced=True,
        source_sha256=d.sha(Path(__file__)),cache_reads=0,FFT=0,NN=0,optimizer_updates=0))
    print(json.dumps(d.read(d.ROOT/'FINALIZER_IO_SYNTHETIC_V02.json')))


def run():
    started=time.monotonic();cpu=time.process_time();os.sched_setaffinity(0,[0,1,2,3])
    p=d.frozen();completed=d.read(d.ROOT/'COMPLETED.json');old=d.read(d.ROOT/'EXIT.json');failure=d.read(d.ROOT/'FAILURE.json')
    assert completed['passed'] and old['exit_code']==1 and old['true_Popen_wait']
    assert 'finally:tables.close()' in failure['error'] and failure['error'].rstrip().endswith('ValueError: I/O operation on closed file.')
    assert 'During handling of' not in failure['error'] and completed['conditions']==18 and completed['segment_source_seed_instances']==6918
    assert completed['identities']['max_bound_fraction']<=1 and completed['protocol_sha256']==d.sha(d.ROOT/'PROTOCOL_V01.json')
    assert completed['source_sha256']==p['sources'][str(d.ROOT/'input_v01/pub_01_s03_ss07_residual_spectrum_run.py')]
    assert json.loads((d.ROOT/'worker.log').read_text().splitlines()[0])==completed
    assert not (Path('/proc')/str(old['PID'])).exists()
    assert completed['RSS_peak']<p['RSS_cap'] and completed['wall_seconds']<p['wall_cap']
    assert len(list((d.ROOT/'tables').glob('*.csv')))==len(completed['table_rows'])
    registry={r['geometry']['rid']:r['geometry'] for r in p['records']};band_keys=set();bias_keys=set();sealed=[]
    strings={'source','subject','family','removed_family','method'}
    for name,expected in completed['table_rows'].items():
        path=d.ROOT/'tables'/(name+'.csv');count=0;NA=0
        with path.open(newline='') as f:
            reader=csv.DictReader(f);assert reader.fieldnames and len(reader.fieldnames)==len(set(reader.fieldnames))
            for row in reader:
                assert None not in row and all(v is not None and v!='' for v in row.values())
                for key,value in row.items():
                    if key in strings:continue
                    if value=='NA':
                        assert key.endswith('ratio') or key.endswith('corr');NA+=1
                    else:assert math.isfinite(float(value)),(name,key,value)
                if 'source' in row:assert row['source'] in ['HELD','IS']
                if 'seed' in row:assert int(row['seed']) in p['seeds']
                if name in ['SEGMENT_BANDS','SEGMENT_BIAS']:
                    rid=int(row['rid']);k=int(row['segment']);g=registry[rid]
                    assert 0<=k<g['segments'] and int(row['start'])==g['start']+3840*k and int(row['stop'])==g['start']+3840*(k+1)
                    key=(row['source'],int(row['seed']),rid,k)
                    if name=='SEGMENT_BANDS':
                        band=int(row['band']);assert 0<=band<7;key=key+(band,);assert key not in band_keys;band_keys.add(key)
                    else:assert key not in bias_keys;bias_keys.add(key)
                count+=1
        assert count==expected and NA==completed['NA_cells'][name]
        sealed.append(dict(path=str(path),rows=count,NA=NA,bytes=path.stat().st_size,sha256=d.sha(path)))
    assert len(band_keys)==48426 and len(bias_keys)==6918
    assert {(s,seed,rid,k) for s,seed,rid,k,b in band_keys}==bias_keys
    d.write(OUT/'COMPLETED.json',dict(passed=True,step='Read-only scalar CSV validation/seal after original duplicate close failure',
        original_exit_code=1,original_exit_sha256=d.sha(d.ROOT/'EXIT.json'),original_FAILURE_sha256=d.sha(d.ROOT/'FAILURE.json'),
        original_COMPUTATION_COMPLETED_sha256=d.sha(d.ROOT/'COMPLETED.json'),production_protocol_sha256=d.sha(d.ROOT/'PROTOCOL_V01.json'),
        finalizer_source_sha256=d.sha(Path(__file__)),table_files=sealed,segment_band_keys=len(band_keys),segment_bias_keys=len(bias_keys),
        wall_seconds=time.monotonic()-started,CPU_seconds=time.process_time()-cpu,real_cache_reads=0,FFT_recomputations=0,NN=0,optimizer_updates=0,
        scientific_original_process_failed_cleanup=True,original_failure_not_overwritten=True))
    print(json.dumps(dict(passed=True,sealed_tables=len(sealed),original_exit_code=1,real_cache_reads=0,FFT_recomputations=0)))


def launch():
    review=d.read(d.ROOT/'FINALIZATION_REVIEW_V02.json')
    assert review['passed'] and review['finalizer_source_sha256']==d.sha(Path(__file__)) and review['protocol_sha256']==d.sha(d.ROOT/'PROTOCOL_V01.json')
    OUT.mkdir(exist_ok=False);start=time.monotonic()
    child=subprocess.Popen([sys.executable,str(Path(__file__)),'run'],stdout=(OUT/'worker.log').open('xb'),stderr=subprocess.STDOUT)
    own=d.ident(child.pid);d.write(OUT/'PROCESS.json',own)
    code=child.wait(timeout=60);d.write(OUT/'EXIT.json',dict(**own,exit_code=code,true_Popen_wait=True,wall_seconds=time.monotonic()-start,real_cache_reads=0,NN=0))
    print(json.dumps(d.read(OUT/'EXIT.json')))
    if code:raise RuntimeError('Read-only finalization failed; original and new failures retained')
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['launch','run','synthetic']);args=parser.parse_args()
    dict(launch=launch,run=run,synthetic=synthetic)[args.action]()
