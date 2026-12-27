import numpy as np
from scipy.ndimage import distance_transform_edt


def divide(a,b):return float(a/b) if b else float('nan')
def confusion(y,p):
    valid=y!=255
    return np.bincount((y[valid]*2+p[valid].astype(np.uint8)).ravel(),minlength=4).astype(np.int64)
def scores(c):
    tn,fp,fn,tp=map(int,c);n=sum(c)
    r=dict(tn=tn,fp=fp,fn=fn,tp=tp,valid_pixels=int(n),accuracy=divide(tn+tp,n))
    for label,a,b,d in [('forest',tp,fp,fn),('nonforest',tn,fn,fp)]:
        r.update({f'precision_{label}':divide(a,a+b),f'recall_{label}':divide(a,a+d),f'f1_{label}':divide(2*a,2*a+b+d),f'iou_{label}':divide(a,a+b+d)})
    r['miou']=float(np.nanmean([r['iou_forest'],r['iou_nonforest']]))
    return r
def error_overlap(y,a,b):
    v=y!=255;ea=v&(a!=y);eb=v&(b!=y);inter=int((ea&eb).sum());union=int((ea|eb).sum())
    return dict(errors_a=int(ea.sum()),errors_b=int(eb.sum()),intersection=inter,union=union,
        jaccard=inter/union if union else 1.,overlap_coefficient=divide(inter,min(ea.sum(),eb.sum())),
        p_error_b_given_a=divide(inter,ea.sum()),p_error_a_given_b=divide(inter,eb.sum()),disagreement=divide(((a!=b)&v).sum(),v.sum()),
        shared_fp=int((v&(y==0)&a&b).sum()),shared_fn=int((v&(y==1)&~a&~b).sum()))
def rescue(y,a,b):
    v=y!=255;ea=v&(a!=y);eb=v&(b!=y)
    r=dict(rescued=int((ea&~eb).sum()),harmed=int((~ea&eb).sum()),baseline_errors=int(ea.sum()),baseline_correct=int((v&~ea).sum()))
    r.update(rescue_fraction=divide(r['rescued'],r['baseline_errors']),harm_fraction=divide(r['harmed'],r['baseline_correct']),net_error_reduction=r['rescued']-r['harmed'])
    for name,k in [('forest',1),('nonforest',0)]:
        r['rescued_'+name]=int((ea&~eb&(y==k)).sum());r['harmed_'+name]=int((~ea&eb&(y==k)).sum())
    return r
def known_boundary(y):
    v=y!=255;boundary=np.zeros_like(v)
    for axis in (0,1):
        a=[slice(None)]*2;b=a.copy();a[axis]=slice(None,-1);b[axis]=slice(1,None);a=tuple(a);b=tuple(b)
        e=v[a]&v[b]&(y[a]!=y[b]);boundary[a]|=e;boundary[b]|=e
    return boundary
def boundary_distance(y):
    boundary=known_boundary(y)
    return distance_transform_edt(~boundary) if boundary.any() else np.full(y.shape,np.inf)
def reconstruct(quadrants):
    assert len(quadrants)==4
    result=np.empty((256,256),dtype=quadrants[0].dtype);coverage=np.zeros((256,256),np.uint8)
    for crop,(r,c) in zip(quadrants,[(0,0),(0,128),(128,0),(128,128)]):
        assert crop.shape==(128,128);result[r:r+128,c:c+128]=crop;coverage[r:r+128,c:c+128]+=1
    assert np.all(coverage==1)
    return result
def aligned(a,b):
    for key in ('source_id','image_sha256','mask_sha256'):
        if a[key]!=b[key]:raise ValueError(f'Alignment mismatch: {key}')
def membership(historical,split):return 'unknown' if historical else 'known_'+split
def paired_bootstrap(a,b,n=2000,seed=42):
    assert a.shape==b.shape and a.ndim==2 and a.shape[1]==4
    index=np.random.default_rng(seed).integers(0,len(a),size=(n,len(a)))
    result=[]
    for ia,ib in zip(a[index].sum(1),b[index].sum(1)):
        result.append(scores(ib)['iou_forest']-scores(ia)['iou_forest'])
    return np.percentile(result,[2.5,97.5]).tolist()
