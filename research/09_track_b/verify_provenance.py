import csv
import hashlib
import json
from pathlib import Path
import pickle

import numpy as np
import tifffile

ROOT=Path(__file__).resolve().parent
DATA=Path("Data/AI_ForestWatch/Forest-Dataset")
PILOT=ROOT/"overnight-district-pilot"
summary=[]
for region in ("karak","hangu","kohistan"):
    p=PILOT/"folds"/region
    manifest=json.loads((p/"manifest.json").read_text())
    plan=json.loads((p/"plan.json").read_text())
    parts={k:v["file_ids"] for k,v in manifest["splits"].items()}
    parts["calibration"]=list(plan["calibration"])
    actual=[]
    for role,ids in parts.items():
        assert all((name.split("_2015_")[0]==region)==(role=="test") for name in ids)
        for name in ids:
            expected=plan["calibration"][name] if role=="calibration" else manifest["files"][name]["sha256"]
            with (DATA/"pickle_data"/name).open("rb") as f:
                actual_hash=hashlib.file_digest(f,"sha256").hexdigest()
            assert actual_hash==expected
            actual.append(actual_hash)
    assert len(actual)==len(set(actual))
    ids=parts["test"]
    textures={}
    sample_info=None
    for name in ids:
        data=pickle.loads((DATA/"pickle_data"/name).read_bytes(),encoding="latin1")
        if sample_info is None:
            sample_info=[dict(type=type(a).__name__,shape=a.shape,dtype=str(a.dtype)) for a in data]
        textures.setdefault(hashlib.sha256(np.ascontiguousarray(data[0]).tobytes()).hexdigest(),[]).append(name)
    rasters=[]
    for path in DATA.rglob(f"landsat8_2015_region_{region}.tif"):
        with tifffile.TiffFile(path) as t:
            tags=t.pages[0].tags
            meta={name: str(tags[name].value) for name in ("DateTime","ImageDescription","GDAL_METADATA","ModelTiepointTag","ModelPixelScaleTag","GeoAsciiParamsTag") if name in tags}
            raster=t.asarray()
        if raster.ndim==3 and raster.shape[0]==11:
            raster=np.moveaxis(raster,0,-1)
        # GDAL band descriptions identify B1–B11 followed by the QA band.
        if raster.ndim==3 and raster.shape[-1]==12 and ">BQA<" in meta.get("GDAL_METADATA",""):
            raster=raster[:,:,:11]
        matched={}
        if raster.ndim==3 and raster.shape[-1]==11:
            h,w,_=raster.shape
            for r in range(0,h-255,256):
                for c in range(0,w-255,256):
                    x=np.nan_to_num(raster[r:r+256,c:c+256])
                    key=hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
                    for n in textures.get(key,[]):
                        matched.setdefault(n,[]).append([r,c])
        rasters.append(dict(path=str(path),metadata=meta,shape=raster.shape,exact_stride256_grid_matches=matched))
    summary.append(dict(district=region,roles={k:len(v) for k,v in parts.items()},
                        verified_source_hashes=len(actual),pickle_payload=sample_info,rasters=rasters))
(ROOT/"provenance_checks.json").write_text(json.dumps(summary,indent=2),encoding="utf8")
for r in summary:
    print(r["district"],r["roles"],r["verified_source_hashes"],[(x["shape"],len(x["exact_stride256_grid_matches"]),list(x["metadata"])) for x in r["rasters"]])

