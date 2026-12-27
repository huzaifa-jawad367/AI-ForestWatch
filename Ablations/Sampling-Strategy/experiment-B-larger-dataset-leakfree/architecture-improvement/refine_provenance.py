"""Read-only non-grid crop matching; do not infer GT provenance from filenames."""
from __future__ import annotations

import gc
import pickle
import tifffile

from common import *


from Docs.document_paths import source_path

def locate(src, image):
    candidates=[]
    # Also search shifted/padded crop origins, rather than only a 256-pixel grid.
    known=np.argwhere(np.isfinite(image[:,:,0]) & (image[:,:,0]!=0))
    known=known[(known[:,0]>3)&(known[:,0]<252)&(known[:,1]>3)&(known[:,1]<252)]
    if not len(known):return [],'no nonzero interior anchor'
    for idx in np.linspace(0,len(known)-1,3,dtype=int):
        ar,ac=known[idx]
        value=float(image[ar,ac,0])
        locations=np.argwhere(np.isclose(src[:,:,0],value,atol=1e-7,rtol=1e-6))
        if len(locations)>10000:continue
        for r,c in locations:
            rr,cc=int(r-ar),int(c-ac)
            if rr<0 or cc<0 or rr+256>src.shape[0] or cc+256>src.shape[1]:continue
            patch=src[r-2:r+3,c-2:c+3,:3]
            expected=image[ar-2:ar+3,ac-2:ac+3,:3]
            if np.allclose(patch,expected,atol=1e-7,rtol=1e-6,equal_nan=True):
                if np.allclose(src[rr:rr+256,cc:cc+256,:11],image[:,:,:11],atol=1e-7,rtol=1e-6,equal_nan=True):
                    if (rr,cc) not in candidates:candidates.append((rr,cc))
        if candidates:break
    return candidates,'three nonzero anchors; matching 5x5 patches and complete 11-band tile at atol 1e-7 / rtol 1e-6'


def main():
    base=ROOT/'Data/AI_ForestWatch/Forest-Dataset'
    sources=base/'all_billion_tree_regions/landsat-8/train_data'
    selected=rows(HERE/'audit/selected_sources.csv')
    results=[];references=[]
    for prefix in ('karak','hangu','kohistan'):
        raw=tifffile.imread(sources/f'landsat8_2015_region_{prefix}.tif')
        fnf=tifffile.imread(sources/f'fnf_self_2015_region_{prefix}.tif')
        finite=np.isfinite(fnf)
        references.append(dict(region=prefix,finite_fraction=float(finite.mean()),finite_values=np.unique(fnf[finite]).tolist()[:30],
            interpretation='unverified FNF reference; not the missing historical GroundTruth raster'))
        for r in selected:
            if r['region']!=prefix:continue
            image,label=pickle.loads((base/'pickle_data'/r['source_id']).read_bytes(),encoding='latin1')
            matches,method=locate(raw,image.astype(np.float32))
            results.append(dict(source_id=r['source_id'],split=r['split'],matches=matches,match_count=len(matches),method=method))
        del raw,fnf;gc.collect()
    atomic_json(HERE/'audit/refined_source_provenance.json',dict(references=references,crop_matches=results))
    matched=sum(r['match_count']>0 for r in results)
    text='## Source provenance follow-up\n\n'
    text+=f'An expanded search checked non-grid crop offsets using radiometric anchors and full 11-band tile matching. {matched} of {len(results)} inspected pickles could be matched to the currently available regional TIFFs. A failed match is not proof of wrong imagery: the original preparation may have used different composites, resampling, clipping, or padding. Those transformations are not recorded per pickle.\n\n'
    text+='| Available FNF file | Finite pixels | Finite values |\n| --- | ---: | --- |\n'
    for r in references:text+=f"| {r['region']} | {r['finite_fraction']:.2%} | {r['finite_values']} |\n"
    text+='\nThe Karak/Hangu FNF references with no finite pixels cannot serve as verified ground-truth sources. The historical generator points to a separate `GroundTruth` directory that is absent. No training-label correction or geometric realignment is applied without verified source provenance. Acquisition dates and seasonal label agreement remain unresolved.\n\n'
    text+='The per-class appearance audit gives forest NDVI means of 0.355 train / 0.316 validation for Karak, 0.415 / 0.410 for Hangu, and 0.343 / 0.373 for Kohistan. These averages do not establish a broad seasonal shift as the cause of failure. Snowlike spectral proxies are essentially absent among Karak/Hangu forest-labelled pixels, so bright display appearance alone must not be called snow.\n\n'
    text+='[Refined pixel matching and finite-value audit](audit/refined_source_provenance.json).\n'
    (HERE/'audit_provenance.md').write_text(text,encoding='utf-8')
    audit_path=HERE/'audit.md'
    audit_text=source_path(audit_path).read_text(encoding='utf-8').split('\n## Source provenance follow-up')[0].rstrip()
    audit_path.write_text(audit_text+'\n\n'+text,encoding='utf-8')
    render_report()
    print(text)


if __name__=='__main__':main()
