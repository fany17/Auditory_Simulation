"""Independent D35 archive check; corrected distinction between source and ZIP members."""
import json,hashlib,zipfile
from pathlib import Path
from html.parser import HTMLParser
from urllib.parse import unquote,urlsplit
run=Path(r"E:/BCI_LFP_EEG/Project/0_EEG_Explanation_Auditory/_worktrees/Auditory_Simulation_ss06/reports/pub_01/s03/incremental_continuity/personal_hq_control/run01")
r=json.loads((run/'ARCHIVE_RECEIPT.json').read_text(encoding='utf-8-sig'))
html=Path(r['report_html']);base=html.parent
bundles=list(base.glob('SOURCE_BUNDLE.zip'))
assert len(bundles)==1,(base,bundles)
zpath=bundles[0]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(html)==r['report_html_sha256'] and html.stat().st_size==r['report_html_bytes']
assert sha(zpath)==r['source_bundle_sha256'] and zpath.stat().st_size==r['source_bundle_zip_bytes']
class Links(HTMLParser):
 def __init__(self):super().__init__();self.links=[];self.images=[]
 def handle_starttag(self,t,attrs):
  d=dict(attrs)
  for k in ['href','src','data-src']:
   if d.get(k):self.links.append(d[k])
  if t=='img' and d.get('src'):self.images.append(d['src'])
q=Links();q.feed(html.read_text(encoding='utf-8'))
local=[]
for s in q.links:
 if s.startswith(('#','http:','https:','data:','mailto:','javascript:')):continue
 raw=unquote(s.split('#',1)[0].split('?',1)[0])
 if not raw:continue
 p=Path(raw) if Path(raw).is_absolute() else base/raw
 local.append(p)
assert all(p.exists() for p in local),[str(p) for p in local if not p.exists()]
assert len(local)==r['local_links'] and len(q.images)==7,(len(local),len(q.images))
with zipfile.ZipFile(zpath) as z:
 assert z.testzip() is None
 members=[i for i in z.infolist() if not i.is_dir()]
 manifest=json.loads(z.read('SOURCE_BUNDLE_MANIFEST.json'))
 bundle=[i for i in members if i.filename.startswith('source_bundle/')]
 assert len(bundle)==r['bundle_files'] and sum(i.file_size for i in bundle)==r['bundle_bytes']
 assert len(members)==len(bundle)+1
 assert len(manifest['files'])==len(bundle)
 for item in manifest['files']:
  payload=z.read('source_bundle/'+item['path'])
  assert len(payload)==item['bytes'] and hashlib.sha256(payload).hexdigest()==item['sha256'],item['path']
 assert z.read('SOURCE_BUNDLE_MANIFEST.json')==(base/'SOURCE_BUNDLE_MANIFEST.json').read_bytes()
 forbidden=[i.filename for i in members if Path(i.filename).suffix.lower() in ('.pt','.pth','.ckpt','.npy','.npz')]
 assert not forbidden,forbidden
 reports=[i.filename for i in members if i.filename.replace('\\','/').endswith('personal_hq_control/run01/REPORT.md')]
 assert len(reports)==1,reports
 assert hashlib.sha256(z.read(reports[0])).hexdigest()==r['final_report_sha256']==sha(run/'REPORT.md')
out=dict(passed=True,scope='Independent local HTML link/byte and source-bundle CRC/member/report checks; no browser rendering or scientific recomputation',
 source_commit=r['source_commit'],HTML_sha256=sha(html),ZIP_sha256=sha(zpath),REPORT_sha256=sha(run/'REPORT.md'),local_links=len(local),missing_links=0,canonical_image_sources=len(q.images),bundle_files=len(bundle),bundle_expanded_bytes=sum(i.file_size for i in bundle),zip_member_files=len(members),zip_expanded_bytes=sum(i.file_size for i in members),manifest_extra_bytes=z.getinfo('SOURCE_BUNDLE_MANIFEST.json').file_size,all_manifest_hashes_checked=len(manifest['files']),checker_v01_failure='Initially compared all ZIP members with source bundle counts; extra embedded manifest explains exact one-file/829243-byte discrepancy; original artifact unchanged',forbidden_payload_extensions=forbidden,NN=0,updates=0)
dest=run/'COORDINATOR_ARCHIVE_CHECK.json'
assert not dest.exists()
dest.write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps(out,ensure_ascii=False))
