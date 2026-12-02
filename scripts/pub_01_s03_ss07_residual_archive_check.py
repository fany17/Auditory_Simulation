"""Independent lightweight D36 archive check; no scientific payload processing."""
from pathlib import Path
from html.parser import HTMLParser
from urllib.parse import urlsplit,unquote
import hashlib,json,zipfile,re
WORK=Path(r"E:/BCI_LFP_EEG/Project/0_EEG_Explanation_Auditory/_worktrees/Auditory_Simulation_ss06")
RUN=WORK/"reports/pub_01/s03/incremental_continuity/residual_spectrum/run01"
ARCH=Path(r"E:/实验室-科研工作-文件/00_ChatGPT/CodexResult/Result/runs/20261203_pub01_s03_ss07_residual_spectrum")
def sha(b): return hashlib.sha256(b).hexdigest()
class Page(HTMLParser):
 def __init__(self):super().__init__();self.links=[];self.imgs=[];self.details=[];self.inside=False
 def handle_starttag(self,tag,attrs):
  a=dict(attrs)
  if tag in ("a","img") and a.get("href" if tag=="a" else "src"):self.links.append(a.get("href" if tag=="a" else "src"))
  if tag=="button" and a.get("data-src"):self.links.append(a["data-src"])
  if tag=="img":self.imgs.append(a)
  if tag=="details":self.inside=True;self.details.append([])
 def handle_endtag(self,tag):
  if tag=="details":self.inside=False
 def handle_data(self,data):
  if self.inside:self.details[-1].append(data)
def norm(s):return "".join(c for c in s if c.isalnum())
def md_visible(s):
 s=re.sub(r"!\[([^\]]*)\]\([^)]*\)",r"\1",s)
 return re.sub(r"\[([^\]]*)\]\([^)]*\)",r"\1",s)
def main():
 receipt=json.loads((ARCH/"ARCHIVE_RECEIPT.json").read_text(encoding="utf-8-sig"))
 manifest=json.loads((ARCH/"SOURCE_BUNDLE_MANIFEST.json").read_text(encoding="utf-8-sig"))
 html=(ARCH/"report.html").read_bytes();zipbytes=(ARCH/"SOURCE_BUNDLE.zip").read_bytes()
 assert len(html)==receipt["report_html_bytes"] and sha(html)==receipt["report_html_sha256"]
 assert len(zipbytes)==receipt["source_bundle_zip_bytes"] and sha(zipbytes)==receipt["source_bundle_sha256"]
 files=manifest["files"];assert len(files)==receipt["bundle_files"]==3454
 assert sum(x["bytes"] for x in files)==receipt["bundle_bytes"]==108434293
 with zipfile.ZipFile(ARCH/"SOURCE_BUNDLE.zip") as z:
  assert z.testzip() is None
  expected={"source_bundle/"+x["path"] for x in files}|{"SOURCE_BUNDLE_MANIFEST.json"}
  assert len(z.infolist())==len(expected)==3455 and set(z.namelist())==expected
  for item in files:
   key=item["path"];data=z.read("source_bundle/"+key)
   assert len(data)==item["bytes"] and sha(data)==item["sha256"],key
   assert (ARCH/"source_bundle"/key).read_bytes()==data,key
   assert Path(key).suffix.lower() not in (".npy",".npz",".pt",".pth",".bdf",".edf"),key
   assert Path(key).name not in ("FINAL_GATE.json","TRAIN_AFFINE.json","TRAIN_AFFINE.npz"),key
  zipexpanded=sum(q.file_size for q in z.infolist())
  assert zipexpanded==receipt["bundle_bytes"]+(ARCH/"SOURCE_BUNDLE_MANIFEST.json").stat().st_size
  rp=RUN.relative_to(WORK).as_posix()+"/REPORT.md"
  assert z.read("source_bundle/"+rp)==(RUN/"REPORT.md").read_bytes()==(ARCH/"COMPLETE_REPORT.md").read_bytes()
  assert sha(z.read("source_bundle/"+rp))==receipt["final_report_sha256"]
 page=Page();text=html.decode("utf-8");page.feed(text)
 assert "\ufffd" not in text
 local=[]
 for link in page.links:
  u=urlsplit(link)
  if not u.scheme and u.path:
   p=(ARCH/unquote(u.path)).resolve()
   assert p.is_relative_to(ARCH.resolve()) and p.exists(),link
   local.append(link)
 assert len(local)==receipt["local_links"]==46
 assert len([i for i in page.imgs if i.get("src")])==5
 assert len([i for i in page.imgs if not i.get("src")])==1
 am=json.loads((ARCH/"archive_manifest.json").read_text(encoding="utf-8-sig"))
 for a in am["artifacts"]:
  b=(ARCH/a["archived_path"]).read_bytes()
  assert len(b)==a["size_bytes"] and sha(b)==a["sha256"]
 assert len(page.details)==receipt["full_chinese_documents"]==9
 docs=["REPORT.md","REVIEW.md","NEXT_SCOPE.md","PLAN.md","COORDINATOR_RESULT_REVIEW.md","COORDINATOR_EXECUTION_REVIEW.md","COORDINATOR_FINAL_REVIEW.md","COORDINATOR_NEXT_DECISION.md","PROBE_CONDITIONAL_EXAMPLE_V01.md"]
 for name,body in zip(docs,page.details):
  lines=[q for q in (RUN/name).read_text(encoding="utf-8-sig").splitlines() if q.strip() and not re.fullmatch(r"[\s|:*-]+",q)]
  assert name in "".join(body)
  assert norm(md_visible(lines[-1])) in norm("".join(body)),name+": missing final substantive line"
 result=dict(passed=True,source_commit=receipt["source_commit"],source_files=len(files),source_bytes=receipt["bundle_bytes"],zip_members=3455,zip_expanded_bytes=zipexpanded,zip_sha256=sha(zipbytes),html_sha256=sha(html),report_sha256=receipt["final_report_sha256"],local_links=46,missing_links=0,canonical_figures=5,modal_empty_images=1,full_documents=9,full_document_final_lines_present=True,independent_payload_sha_and_crc_checked=True,browser_render_verified=False,scientific_arrays_or_NN_read=0,source_sha256=sha(Path(__file__).read_bytes()))
 (RUN/"COORDINATOR_ARCHIVE_CHECK.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
 print(json.dumps(result))
if __name__=="__main__":main()

