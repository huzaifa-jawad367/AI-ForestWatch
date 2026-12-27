"""Screen image overlaps that could survive mild radiometric changes."""
from collections import Counter, defaultdict
import csv
import cv2
import numpy as np

from audit import OUT, as_csv, load, cross_roles

cv2.setNumThreads(2)
cv2.setRNGSeed(42)


def feature_image(array):
    bands = np.asarray(array[..., (3, 4, 5)], dtype=np.float32)
    result = np.zeros(bands.shape[:2], dtype=np.float32)
    for band in np.moveaxis(bands, -1, 0):
        valid = np.isfinite(band) & (band != 0)
        if valid.any():
            low, high = np.percentile(band[valid], (2, 98))
            result += np.where(valid, np.clip((band-low)/max(high-low, 1e-8), 0, 1), 0)
    return np.uint8(result * (255 / 3))


def main():
    with (OUT/"source_ledger.csv").open(newline="", encoding="utf8") as stream:
        rows = list(csv.DictReader(stream))
    names = [row["source"] for row in rows]
    protocols = ["temp_split_seed42_leakfree","temp_split_seed42","karak","hangu","kohistan"]
    roles = {protocol:{r["source"]:r[protocol] for r in rows if r[protocol]!="unused"} for protocol in protocols}
    detector = cv2.SIFT_create(nfeatures=120)
    descriptors, coords, owners = [], [], []
    for i, name in enumerate(names):
        x, _ = load(name)
        image = feature_image(x)
        mask = cv2.erode((image>0).astype(np.uint8),np.ones((9,9),np.uint8))
        points, vectors = detector.detectAndCompute(image,mask)
        if vectors is not None:
            root = np.sqrt(vectors / np.maximum(vectors.sum(axis=1,keepdims=True),1e-8))
            descriptors.append(root)
            coords.extend(point.pt for point in points)
            owners.extend([i]*len(points))
    descriptors = np.concatenate(descriptors)
    coords = np.asarray(coords,dtype=np.float32)
    owners = np.asarray(owners)
    index = cv2.flann_Index(descriptors,dict(algorithm=1,trees=4))
    matches, distances = index.knnSearch(descriptors, 5, params=dict(checks=48))
    pairs = defaultdict(list)
    for i, (hits, distance) in enumerate(zip(matches,distances)):
        eligible = [(int(j),d) for j,d in zip(hits,distance) if j>=0 and owners[j]!=owners[i]]
        if len(eligible)<2 or eligible[0][1] >= .72**2 * eligible[1][1]:
            continue
        j,_ = eligible[0]
        a,b = (i,j) if owners[i]<owners[j] else (j,i)
        pairs[int(owners[a]),int(owners[b])].append((a,b))
    candidates = []
    verified = 0
    for (a,b), linked in pairs.items():
        relation = cross_roles(names[a],names[b],roles)
        linked = np.asarray(sorted(set(linked)))
        if not relation or len(linked)<5:
            continue
        verified += 1
        src,dst = coords[linked[:,0]],coords[linked[:,1]]
        transform, inliers = cv2.estimateAffinePartial2D(src,dst,ransacReprojThreshold=2)
        if transform is None:
            continue
        keep = inliers.ravel().astype(bool)
        if keep.sum()<5:
            continue
        span = min(np.ptp(src[keep],axis=0))
        if span < 20:
            continue
        aa,_ = load(names[a]); bb,_ = load(names[b])
        aa,bb = feature_image(aa),feature_image(bb)
        warped = cv2.warpAffine(aa,transform,(256,256))
        shared = (warped>0)&(bb>0)
        corr = float(np.corrcoef(warped[shared],bb[shared])[0,1]) if shared.sum()>1000 else 0.
        candidates.append(dict(tile_a=names[a],tile_b=names[b],matches=len(linked),
                               inliers=int(keep.sum()),span=float(span),correlation=corr,
                               area=int(shared.sum()),cross_roles=relation,
                               affine=repr(transform.tolist())))
    candidates.sort(key=lambda row:-row["correlation"])
    as_csv("feature_overlap_candidates.csv",candidates,
           ["tile_a","tile_b","matches","inliers","span","correlation","area","cross_roles","affine"])
    print(f"Tiles with features: {len(set(owners))}/{len(names)}. Descriptors: {len(coords)}. Cross-role pairs with >=5 matches: {verified}.")
    print(f"Affine candidates with >=5 inliers and >=20px span: {len(candidates)}.")
    for row in candidates[:10]:
        print(row)


if __name__ == "__main__":
    main()
