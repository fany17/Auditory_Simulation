"""2203-only public source acquisition/metadata, no author imports or NN/data.

Official HQ source stays server-only until a redistribution license is found.
No clone, Git initialization, dataset/weight request, or model execution.
"""
import argparse
import ast
import base64
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import urllib.error
import urllib.request

ROOT=Path('/sata5/fanyu/auditory_simulation_m6a/pub_01/s03_hq_decaf_interfaces_20261202')
REPO='jkyunnng/HappyQuokka_system_for_EEG_Challenge'
API='https://api.github.com/repos/'+REPO


def request(url):
    req=urllib.request.Request(url,headers={'User-Agent':'PUB-01-SS07-source-metadata','Accept':'application/vnd.github+json' if url.startswith('https://api.github.com/') else '*/*'})
    for attempt in range(2):
        try:
            with urllib.request.urlopen(req,timeout=20) as response:return response.read()
        except urllib.error.HTTPError:raise
        except (TimeoutError,urllib.error.URLError,OSError):
            if attempt==1:raise


def save_json(path,obj):
    with path.open('x') as f:json.dump(obj,f,indent=2,allow_nan=False);f.write('\n')


def acquire(resume=False):
    if resume:
        assert not (ROOT/'SOURCE_ACQUISITION_COMPLETED.json').exists()
        repo=json.loads((ROOT/'HQ_REPOSITORY.json').read_text());commit=json.loads((ROOT/'HQ_COMMIT.json').read_text());tree=json.loads((ROOT/'HQ_TREE.json').read_text())
    else:
        ROOT.mkdir(mode=0o700,exist_ok=False)
        with ThreadPoolExecutor(max_workers=2) as pool:
            repo_future=pool.submit(request,API);commit_future=pool.submit(request,API+'/commits/main')
            repo=json.loads(repo_future.result());commit=json.loads(commit_future.result())
        tree=json.loads(request(API+'/git/trees/'+commit['commit']['tree']['sha']+'?recursive=1'))
        save_json(ROOT/'HQ_REPOSITORY.json',repo);save_json(ROOT/'HQ_COMMIT.json',commit);save_json(ROOT/'HQ_TREE.json',tree)
    pin=commit['sha']
    assert not tree.get('truncated')
    entries=[e for e in tree['tree'] if e['type']=='blob' and (Path(e['path']).suffix.lower() in ['.py','.md'] or Path(e['path']).name.lower().startswith(('license','copying','notice','requirements')))]
    folder=ROOT/'server_only_sources'/pin;folder.mkdir(parents=True,mode=0o700,exist_ok=resume)
    def one(entry):
        name=entry['path'];url='https://raw.githubusercontent.com/'+REPO+'/'+pin+'/'+name;path=folder/name
        cached=path.exists()
        if cached:raw=path.read_bytes()
        else:
            blob=json.loads(request(API+'/git/blobs/'+entry['sha']))
            assert blob['encoding']=='base64';raw=base64.b64decode(blob['content'])
        assert hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()==entry['sha']
        path.parent.mkdir(parents=True,exist_ok=True)
        if not cached:
            with path.open('xb') as f:f.write(raw)
        if name.endswith('.py'):ast.parse(raw.decode('utf-8-sig'),filename=name)
        return dict(path=name,server_path=str(path),bytes=len(raw),git_blob=entry['sha'],sha256=hashlib.sha256(raw).hexdigest(),permalink=url,transport='existing verified bytes' if cached else 'GitHub blob API (raw endpoint timed out)')
    with ThreadPoolExecutor(max_workers=4) as pool:rows=list(pool.map(one,entries))
    with (ROOT/'HQ_SOURCE_INDEX.csv').open('x',newline='') as f:
        writer=csv.DictWriter(f,list(rows[0]));writer.writeheader();writer.writerows(rows)
    license_paths=[e['path'] for e in tree['tree'] if Path(e['path']).name.lower().startswith(('license','copying','notice'))]
    result=dict(task='PUB-01-S03_SS07',stage='INTERFACE_PREPARATION_ONLY',captured_UTC=datetime.now(timezone.utc).isoformat(),repository=REPO,
        commit=pin,tree=commit['commit']['tree']['sha'],default_branch=repo['default_branch'],repository_license=repo.get('license'),license_paths=license_paths,
        source_files=len(rows),source_bytes=sum(r['bytes'] for r in rows),server_only_source_root=str(folder),
        code_redistribution_status='No affirmative license found: do not vendor official HQ in local project' if not license_paths and not repo.get('license') else 'Review exact repository/file license before vendoring',
        repository_files=[e['path'] for e in tree['tree'] if e['type']=='blob'],
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        author_modules_imported=0,author_commands_executed=0,NN_forwards=0,fits=0,optimizer_updates=0,dataset_or_weight_downloads=0,scientific_signal_array_reads=0)
    save_json(ROOT/'SOURCE_ACQUISITION_COMPLETED.json',result);print(json.dumps(result),flush=True)


def decaf(resume=False):
    """Reuse the previously reviewed MIT sources and fetch only missing text."""
    pin='f4c5dbeafa93e97abb32bf189d6d1b5cb6df3332'
    required=['LICENSE','configs/baseline_config.py','configs/two_branch_recursive_config.py','configs/happyquoka_config.py',
        'train_models_3.sh','train_model.py','create_filelist_recursive.py','src/data/data_utils.py','src/data/eeg_dataloader.py',
        'src/models/happyquoka.py','src/models/two_branch_model_recursive.py','src/models/envelope_forecaster.py',
        'src/models/registry.py','src/models/model_factory.py','src/train/trainer.py','src/train/losses.py',
        'src/train/loss_factory.py','src/train/optimizer_schedule.py']
    with (ROOT/'DECAF_SOURCE_INDEX.csv').open() as f:index={r['path']:r for r in csv.DictReader(f)}
    out=ROOT/'fixed_decaf_canonical';out.mkdir(mode=0o700,exist_ok=resume);rows=[]
    for name in required:
        row=index.get(name);old=ROOT/'fixed_decaf'/name
        if row is None:
            blob=json.loads(request('https://api.github.com/repos/carankt/DECAF/contents/'+name+'?ref='+pin))
            assert blob['encoding']=='base64';raw=base64.b64decode(blob['content']);row=dict(git_blob=blob['sha']);transport='fixed commit contents API; dependency absent from old49-text index'
        elif (out/name).exists():
            raw=(out/name).read_bytes();transport='existing canonical verified source'
        elif old.exists():
            raw=old.read_bytes();transport='existing reviewed MIT source'
            if hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()!=row['git_blob']:
                raw=raw.replace(b'\r\n',b'\n');transport='existing source; canonical Git LF verified'
        else:
            blob=json.loads(request('https://api.github.com/repos/carankt/DECAF/git/blobs/'+row['git_blob']))
            assert blob['encoding']=='base64';raw=base64.b64decode(blob['content']);transport='fixed Git blob API, missing source text only'
        assert hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()==row['git_blob']
        path=out/name;path.parent.mkdir(parents=True,exist_ok=True)
        if path.exists():assert path.read_bytes()==raw
        else:
            with path.open('xb') as f:f.write(raw)
        if name.endswith('.py'):ast.parse(raw.decode('utf-8-sig'),filename=name)
        rows.append(dict(path=name,server_path=str(path),bytes=len(raw),git_blob=row['git_blob'],sha256=hashlib.sha256(raw).hexdigest(),transport=transport,
            permalink='https://github.com/carankt/DECAF/blob/'+pin+'/'+name))
    with (ROOT/'DECAF_NECESSARY_SOURCE_INDEX.csv').open('x',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
    result=dict(commit=pin,source_files=len(rows),source_bytes=sum(r['bytes'] for r in rows),license='MIT, exact existing LICENSE retained',
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),author_modules_imported=0,author_commands_executed=0,
        NN_forwards=0,fits=0,optimizer_updates=0,dataset_or_weight_downloads=0,scientific_signal_array_reads=0)
    save_json(ROOT/'DECAF_SOURCE_REUSE_COMPLETED.json',result);print(json.dumps(result),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=['acquire','decaf']);parser.add_argument('--resume',action='store_true');args=parser.parse_args()
    if args.action=='acquire':acquire(args.resume)
    else:decaf(args.resume)
