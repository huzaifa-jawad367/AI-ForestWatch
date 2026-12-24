"""Fallback for historical report-generator reads after documentation relocation.

Native, freshly generated reports take precedence. Otherwise return the exact
archived source text, rather than feeding editorial/navigation text to report
assemblers. This does not redirect writes or change experiment data paths.
"""
from functools import lru_cache
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parent.parent

@lru_cache(maxsize=1)
def _sources():
    manifest_path = ROOT / 'Docs/document_manifest.json'
    if not manifest_path.is_file():
        return {}
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    return {str((ROOT/r['source']).resolve()).casefold(): ROOT/r['source_archive']
        for r in manifest['documents']}

def source_path(path):
    if not isinstance(path, Path) or path.suffix.lower() != '.md' or path.exists():
        return path
    return _sources().get(str(path.resolve()).casefold(), path)

def writable_source(path):
    """Restore native text before appending, preserving the archived original."""
    archived=source_path(path)
    if archived != path:
        path.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(archived,path)
    return path
