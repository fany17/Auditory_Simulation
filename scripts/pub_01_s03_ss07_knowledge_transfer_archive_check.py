"""Independent D49 archive bytes, CRC, links and full-text completeness check."""
from pathlib import Path
from html.parser import HTMLParser
from urllib.parse import urlsplit, unquote
import hashlib
import json
import re
import zipfile
import argparse

WORK = Path(r'E:/BCI_LFP_EEG/Project/0_EEG_Explanation_Auditory/_worktrees/Auditory_Simulation_ss06')
RUN = WORK / 'reports/pub_01/s03/incremental_continuity/knowledge_transfer/run01'
ARCH = None
REPORT_SHA = '5df2cd224f7ac04e504d5d35bb4d3ad9cbfde3cf944f3ed8e80c7dd8f9f1193e'


def sha(data):
    return hashlib.sha256(data).hexdigest()


class Page(HTMLParser):
    def __init__(self):
        super().__init__(); self.links=[]; self.images=[]; self.documents=[]; self.depth=0

    def handle_starttag(self, tag, attrs):
        attrs=dict(attrs)
        if tag in ('a','img'):
            key='href' if tag=='a' else 'src'
            if attrs.get(key):self.links.append(attrs[key])
        if tag=='button' and attrs.get('data-src'):self.links.append(attrs['data-src'])
        if tag=='img':self.images.append(attrs)
        if tag=='details':
            if self.depth==0:self.documents.append([])
            self.depth+=1

    def handle_endtag(self, tag):
        if tag=='details':self.depth-=1

    def handle_data(self, value):
        if self.depth:self.documents[-1].append(value)


def norm(text):
    return ''.join(x for x in text if x.isalnum())


def visible(text):
    text=re.sub(r'!\[([^\]]*)\]\([^)]*\)',r'\1',text)
    return re.sub(r'\[([^\]]*)\]\([^)]*\)',r'\1',text)


def main():
    receipt=json.loads((ARCH/'ARCHIVE_RECEIPT.json').read_text(encoding='utf-8-sig'))
    manifest=json.loads((ARCH/'SOURCE_BUNDLE_MANIFEST.json').read_text(encoding='utf-8-sig'))
    html=(ARCH/'report.html').read_bytes(); payload=(ARCH/'SOURCE_BUNDLE.zip').read_bytes()
    assert sha(html)==receipt['report_html_sha256'] and len(html)==receipt['report_html_bytes']
    assert sha(payload)==receipt['source_bundle_sha256'] and len(payload)==receipt['source_bundle_zip_bytes']
    files=manifest['files'];assert len(files)==receipt['bundle_files']
    assert not any(x['path'].endswith('knowledge_transfer/run01/COORDINATOR_NEXT_SCOPE.md') for x in files), 'Future uncommitted scope must not be in frozen archive'
    assert sum(x['bytes'] for x in files)==receipt['bundle_bytes']
    with zipfile.ZipFile(ARCH/'SOURCE_BUNDLE.zip') as z:
        assert z.testzip() is None
        names={'source_bundle/'+x['path'] for x in files}|{'SOURCE_BUNDLE_MANIFEST.json'}
        assert len(z.infolist())==len(names) and set(z.namelist())==names
        prefix='source_bundle/'+RUN.relative_to(WORK).as_posix()+'/'
        for required in ['coordinator_audit_v01/FAILURE.json','coordinator_audit_v01/EXIT.json',
                         'coordinator_audit_v02/COMPLETED.json','coordinator_audit_v02/EXIT.json',
                         'COORDINATOR_NUMERIC_REVIEW.md','COORDINATOR_FINAL_REVIEW.json']:
            assert prefix+required in names,required

        for row in files:
            data=z.read('source_bundle/'+row['path'])
            assert len(data)==row['bytes'] and sha(data)==row['sha256'],row['path']
            assert (ARCH/'source_bundle'/row['path']).read_bytes()==data,row['path']
            assert Path(row['path']).suffix.lower() not in ('.npy','.npz','.pt','.pth','.edf','.bdf')
            assert Path(row['path']).name not in ('FINAL_GATE.json','TRAIN_AFFINE.json')
        expanded=sum(x.file_size for x in z.infolist())
        assert expanded==receipt['bundle_bytes']+(ARCH/'SOURCE_BUNDLE_MANIFEST.json').stat().st_size
        report=z.read('source_bundle/'+RUN.relative_to(WORK).as_posix()+'/REPORT.md')
        assert report==(RUN/'REPORT.md').read_bytes()==(ARCH/'COMPLETE_REPORT.md').read_bytes()
        assert sha(report)==receipt['final_report_sha256']==REPORT_SHA
    page=Page();page.feed(html.decode('utf-8'));assert '\ufffd' not in html.decode('utf-8')
    links=[]
    for link in page.links:
        u=urlsplit(link)
        if not u.scheme and u.path:
            p=(ARCH/unquote(u.path)).resolve()
            assert p.is_relative_to(ARCH.resolve()) and p.exists(),link
            links.append(link)
    assert len(links)==receipt['local_links']
    assert len([x for x in page.images if x.get('src')])==5
    assert len([x for x in page.images if not x.get('src')])==1
    archive=json.loads((ARCH/'archive_manifest.json').read_text(encoding='utf-8-sig'))
    for item in archive['artifacts']:
        data=(ARCH/item['archived_path']).read_bytes()
        assert len(data)==item['size_bytes'] and sha(data)==item['sha256']
    assert len(page.documents)==receipt['full_chinese_documents']
    checked=[];candidates=sorted(RUN.glob('*.md'),key=lambda p:len(p.name),reverse=True)
    for body in page.documents:
        text=''.join(body);heading=text[:250]
        name=next(p for p in candidates if heading.startswith(p.name+' '))
        assert name.name not in checked,'Duplicate whole document'
        target=norm(text)
        for line in name.read_text(encoding='utf-8-sig').splitlines():
            normalized=norm(visible(line))
            if normalized:assert normalized in target,name.name+': missing substantive line '+line[:100]
        checked.append(name.name)
    assert {'REPORT.md','REVIEW.md','NEXT_SCOPE.md','COORDINATOR_FINAL_REVIEW.md'}.issubset(checked)
    result=dict(passed=True,source_commit=receipt['source_commit'],source_files=len(files),
                source_bytes=receipt['bundle_bytes'],zip_members=len(names),zip_expanded_bytes=expanded,
                zip_sha256=sha(payload),html_sha256=sha(html),report_sha256=REPORT_SHA,
                local_links=len(links),missing_links=0,canonical_figures=5,empty_modal_images=1,
                full_documents=checked,all_substantive_document_lines_present=True,
                independent_bytes_and_CRC_verified=True,browser_render_verified=False,
                scientific_arrays_NN_or_fits=0,source_sha256=sha(Path(__file__).read_bytes()))
    (RUN/'COORDINATOR_ARCHIVE_CHECK.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--archive',required=True)
    args=parser.parse_args();ARCH=Path(args.archive)
    main()
