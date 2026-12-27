"""Validate archive coverage, local links, figures and source preservation."""
import ast
import hashlib
import json
from pathlib import Path
import re
import sys
from urllib.parse import unquote

ROOT=Path(__file__).resolve().parents[2]
DOCS=ROOT/'Docs'
sys.path.insert(0,str(ROOT))
from Docs.document_paths import source_path

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    manifest=json.loads((DOCS/'document_manifest.json').read_text(encoding='utf-8'))
    documents=sorted(DOCS.glob('[0-9]*-*.md'),key=lambda p:int(p.name.split('-')[0]))
    assert [int(p.name.split('-')[0]) for p in documents]==list(range(1,len(documents)+1))
    assert len(documents)>=53
    assert len(manifest['documents'])==50
    assert not list((ROOT/'Ablations/Sampling-Strategy').rglob('*.md'))
    assert not list((ROOT/'analysis/unified_failure_audit').rglob('*.md'))
    errors=[];links=images=0
    for entry in manifest['documents']:
        original=ROOT/entry['source'];archive=ROOT/entry['source_archive']
        assert sha(archive)==entry['source_sha256']
        assert source_path(original)==archive
        assert (ROOT/entry['destination']).is_file()
        assert sha(ROOT/entry['destination'])==entry['document_sha256']
    for document in documents:
        text=document.read_text(encoding='utf-8')
        chunks=re.split(r'(^```[^\n]*\n.*?^```\s*$)',text,flags=re.M|re.S)
        for chunk in chunks:
            if chunk.startswith('```'):continue
            for match in re.finditer(r'(!?)\[[^\]\n]*\]\((<[^>]+>|[^)\n]+)\)',chunk):
                target=match[2].strip().strip('<>')
                if target.startswith(('#','http:','https:','mailto:','data:','app:','plugin:')):continue
                target=re.sub(r'\s+("[^"]*"|\x27[^\x27]*\x27)$','',target)
                path=(document.parent/unquote(target.partition('#')[0])).resolve()
                links+=1
                if match[1]:images+=1
                if not path.exists():errors.append(dict(document=document.name,target=target))
    for entry in manifest['figures']:
        assert sha(ROOT/entry['destination'])==entry['sha256']
        assert sha(ROOT/entry['source'])==entry['sha256']
    from PIL import Image
    raster_count=0
    for image in (DOCS/'assets').rglob('*'):
        if image.suffix.lower() in {'.png','.jpg','.jpeg','.gif','.webp'}:
            with Image.open(image) as frame:frame.verify()
            raster_count+=1
    assert not errors,errors
    for path in [*DOCS.glob('*.py'),*(DOCS/'tools').glob('*.py')]:ast.parse(path.read_text(encoding='utf-8'))
    result=dict(status='passed',numbered_documents=len(documents),moved_source_documents=50,
        source_hashes_verified=50,preserved_original_figures=len(manifest['figures']),
        raster_images_verified=raster_count,local_links_checked=links,image_references_checked=images,
        broken_links=errors,training_launched=False,inference_launched=False)
    (DOCS/'validation_report.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
