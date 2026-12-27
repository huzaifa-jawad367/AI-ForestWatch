"""Read-only inventory of source rasters and available geospatial readers."""
import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
output = {'readers': {}, 'sources': [], 'disk': {}}
for name in ('rasterio', 'tifffile', 'osgeo', 'scipy'):
    output['readers'][name] = importlib.util.find_spec(name) is not None
import shutil
output['disk'] = dict(zip(('total', 'used', 'free'), shutil.disk_usage(ROOT)))
data = ROOT / 'Data/AI_ForestWatch/Forest-Dataset'
for region in ('karak', 'hangu', 'kohistan'):
    for path in sorted(data.rglob('*.tif')):
        if region not in path.stem:
            continue
        item = {'path': str(path.relative_to(ROOT))}
        if output['readers']['rasterio']:
            import rasterio
            with rasterio.open(path) as ds:
                item.update(width=ds.width, height=ds.height, count=ds.count,
                            crs=str(ds.crs), transform=list(ds.transform),
                            bounds=list(ds.bounds), dtype=list(ds.dtypes),
                            nodata=ds.nodata, descriptions=list(ds.descriptions), tags=ds.tags())
        elif output['readers']['tifffile']:
            import tifffile
            with tifffile.TiffFile(path) as ds:
                item.update(series=[{'shape': list(s.shape), 'axes': s.axes} for s in ds.series],
                            tags={k:str(v.value)[:500] for k,v in ds.pages[0].tags.items()})
        output['sources'].append(item)
(HERE / 'source_probe.json').write_text(json.dumps(output, indent=2), encoding='utf-8')
print(json.dumps(output, indent=2))
