"""Raw physical-band validity, distinguished from model preprocessing."""
from .common import *


def run(out):
    sources=csvread(out/'source_inventory.csv');models=read(out/'models.json');bands=[];tiles=[]
    for source in sources:
        image,y=load_arrays(source['path']);raw=image[:,:,:11];valid=y!=255
        zero=np.all(raw==0,axis=2);bad=~np.isfinite(raw).all(2);rgb_zero=np.all(raw[:,:,[3,2,1]]==0,axis=2)
        row=dict(source_id=source['source_id'],split=source['split'],region=source['region'],valid_pixels=int(valid.sum()),forest_pixels=int((y==1).sum()),labelled_all_zero_physical_pixels=int((zero&valid).sum()),forest_all_zero_physical_pixels=int((zero&(y==1)).sum()),labelled_any_nonfinite_physical_pixels=int((bad&valid).sum()),forest_any_nonfinite_physical_pixels=int((bad&(y==1)).sum()),labelled_all_zero_rgb_pixels=int((rgb_zero&valid).sum()))
        for band in range(11):
            a=raw[:,:,band];finite=np.isfinite(a);values=a[finite]
            stats=dict(source_id=source['source_id'],split=source['split'],band=band+1,stage='raw pickle before nan_to_num and normalization',finite_fraction=float(finite.mean()),mean=float(values.mean()) if len(values) else None,sd=float(values.std()) if len(values) else None)
            if len(values):stats.update({f'q{q}':float(value) for q,value in zip((1,5,50,95,99),np.percentile(values,[1,5,50,95,99]))})
            bands.append(stats)
        if source['split']=='val':
            errors=[]
            for model in models:
                with np.load(out/'cache'/model['model_id']/(source['source_id']+'.npz')) as a:
                    assert np.array_equal(y,a['target']);errors.append((a['pred_0p5']!=y)&valid)
            common=np.logical_and.reduce(errors)
            row.update(shared_errors=int(common.sum()),shared_errors_on_zero_physical=int((common&zero).sum()),shared_errors_on_nonfinite_physical=int((common&bad).sum()))
        tiles.append(row)
    table(out/'raw_band_distributions.csv',bands);table(out/'raw_input_validity.csv',tiles)
    summary=[]
    for split in ('train','val','test'):
        group=[r for r in tiles if r['split']==split]
        counts={key:sum(int(r.get(key,0)) for r in group) for key in ('valid_pixels','forest_pixels','labelled_all_zero_physical_pixels','forest_all_zero_physical_pixels','labelled_any_nonfinite_physical_pixels','forest_any_nonfinite_physical_pixels','labelled_all_zero_rgb_pixels','shared_errors','shared_errors_on_zero_physical','shared_errors_on_nonfinite_physical')}
        summary.append(dict(split=split,source_tiles=len(group),**counts))
    table(out/'raw_input_validity_summary.csv',summary)
    (out/'raw_input_notes.md').write_text('raw_band_distributions.csv measures physical bands 1–11 directly from the pickle before nan_to_num. Existing b1–b18 fields in dataset_audit.csv describe the shared model-input index-expansion stage, which follows nonfinite replacement for 11-band sources. Raw finite fractions must not be inferred from those postprocessing fields. An all-zero observation is a numerical flag consistent with padding/missing imagery, not automatic proof of a wrong label. No pixels were newly masked or edited. Shared-error counts refer only to the matched validation caches and remain defined relative to provided annotations.\n',encoding='utf-8')


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();run(ROOT/a.output)
