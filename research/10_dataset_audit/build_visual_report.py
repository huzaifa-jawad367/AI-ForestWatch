"""Build the visual audit PDF from the saved audit tables."""
from pathlib import Path
from tempfile import TemporaryDirectory
import textwrap

import matplotlib as mpl
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import FuncFormatter, PercentFormatter
import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt
import tifffile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "output/pdf/AI-ForestWatch_Dataset_and_Leakage_Audit.pdf"
DISTRICT_MASKS = (ROOT / "Data/AI_ForestWatch/Forest-Dataset"
                  / "District_Shapefiles_as_Clipping_bands-20210913T193233Z-001"
                  / "District_Shapefiles_as_Clipping_bands")
PAPER = "https://annuszulfiqar2021.github.io/papers/jars-spie-accepted-work.pdf"
OUT.parent.mkdir(parents=True, exist_ok=True)
ledger = pd.read_csv(HERE / "source_ledger.csv")
stats = pd.read_csv(HERE / "district_role_statistics.csv")
counts = pd.read_csv(HERE / "split_counts.csv")
bindings = pd.read_csv(HERE / "checkpoint_bindings.csv")
small = pd.read_csv(ROOT / "analysis/unified_failure_audit/20261018T204448Z/small_large_membership.csv")
DEFAULT = "temp_split_seed42_leakfree"
LEGACY = "temp_split_seed42"
PIXELS_PER_TILE = 256**2
NOMINAL_KM2_PER_PIXEL = .03**2
YEARS = list(range(2014, 2021))
PAGE_COUNT = 8
INK, MUTED, NAVY, BLUE, TEAL, ORANGE, PALE = (
    "#14303A", "#45616D", "#153542", "#37769B", "#007A6E", "#A64524", "#EAF3F3"
)
ROLES = ["train", "val", "calibration", "test"]
ROLE_NAMES = ["Train", "Validation", "Calibration", "Test"]
COLORS = [NAVY, BLUE, "#82B8BE", TEAL]
NAMES = {DEFAULT: "Default large dataset", "karak": "Karak", "hangu": "Hangu", "kohistan": "Kohistan"}
SPLIT_ROLES = ["train", "val", "test"]
SPLIT_NAMES = ["Train", "Validation", "Test"]
SPLIT_COLORS = [NAVY, BLUE, TEAL]
SOURCE_LABELS = {"lower_dir": "Lower Dir", "upper_dir": "Upper Dir", "tor_ghar": "Tor Ghar"}
mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
                     "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": INK,
                     "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})


def page(number, tag, title, deck, source):
    f = plt.figure(figsize=(11.7, 8.3), facecolor="white")
    f.text(.055, .946, tag.upper(), color=TEAL, size=10, weight="bold")
    f.text(.055, .881, title, weight="bold", size=25)
    f.text(.055, .836, deck, size=11, color=MUTED)
    f.add_artist(plt.Line2D([.055, .945], [.073, .073], transform=f.transFigure, color="#CADADB"))
    f.text(.055, .037, source, color=MUTED, size=8.2)
    f.text(.942, .037, f"{number:02d} / {PAGE_COUNT:02d}", color=TEAL, size=9, ha="right", weight="bold")
    return f


def section(f, x, y, text):
    f.text(x, y, text, size=13, weight="bold")


def caption(f, x, y, text, width=113):
    f.text(x, y, textwrap.fill(text, width), size=10, color=MUTED, va="top", linespacing=1.45)


def table(f, rect, headers, rows, widths, fontsize=10, accent=None):
    ax = f.add_axes(rect)
    ax.axis("off")
    t = ax.table(cellText=rows, colLabels=headers, colWidths=widths, cellLoc="left",
                 colLoc="left", bbox=[0, 0, 1, 1])
    t.auto_set_font_size(False)
    t.set_fontsize(fontsize)
    for (r, c), cell in t.get_celld().items():
        cell.set_edgecolor("white")
        cell.PAD = .065
        if r == 0:
            cell.set_facecolor(NAVY)
            cell.set_text_props(color="white", weight="bold")
        else:
            cell.set_facecolor("#F1F6F6" if r % 2 else "#E5EFEF")
            if accent and (r, c) in accent:
                cell.set_facecolor("#F8E5DB")
                cell.set_text_props(color=ORANGE, weight="bold")
    return t


def flow(f, x, y, w, h, headline, body):
    f.add_artist(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.004,rounding_size=.007",
                               transform=f.transFigure, facecolor=PALE, edgecolor="none"))
    f.text(x+.012,y+h-.038,headline,weight="bold",size=11)
    caption(f,x+.012,y+h-.060,body,29)


def chart_axes(ax, axis="x"):
    if axis:
        ax.grid(axis=axis, color="#DDE7E8", linewidth=.75)
    ax.set_axisbelow(True)
    ax.spines[["left", "bottom"]].set_visible(False)
    ax.tick_params(length=0)


def year_breakdown():
    records = []
    for protocol in [*NAMES, LEGACY]:
        for role in ROLES:
            sources = ledger.loc[ledger[protocol] == role]
            if sources.empty:
                continue
            for year in sorted(set(YEARS) | set(sources.filename_year)):
                cohort = sources[sources.filename_year == year]
                known = int(cohort.forest.sum() + cohort.nonforest.sum())
                pixels = PIXELS_PER_TILE * len(cohort)
                assert known + cohort.unknown.sum() == pixels
                records.append({
                    "protocol": protocol, "role": role, "filename_year": year,
                    "tiles": len(cohort), "tile_pixels": pixels, "known_label_pixels": known,
                    "nominal_tile_km2": pixels * NOMINAL_KM2_PER_PIXEL,
                    "nominal_known_label_km2": known * NOMINAL_KM2_PER_PIXEL,
                    "tiles_with_verified_imagery_year": cohort.imagery_year_verified.count(),
                })
    data = pd.DataFrame(records)
    data.to_csv(HERE / "year_role_distribution.csv", index=False, float_format="%.4f")
    return data


def district_context(ax, districts):
    # Clipping masks show district context. The source pickles have no tile coordinates.
    cell_step = 12
    label_positions = {"karak": (72.02, 33.17), "hangu": (70.53, 33.93), "kohistan": (74.15, 35.57)}
    for district in districts:
        path = DISTRICT_MASKS / f"{district}_shapefile.tif"
        with tifffile.TiffFile(path) as raster:
            tag = raster.pages[0].tags
            assert raster.geotiff_metadata["GeographicTypeGeoKey"] == 4326
            assert raster.geotiff_metadata["GTRasterTypeGeoKey"] == 1
            dx, dy, _ = tag[33550].value
            col, row, _, lon, lat, _ = tag[33922].value
            mask = raster.asarray()[::cell_step, ::cell_step] == 1
        xs = lon + (np.arange(mask.shape[1]) * cell_step + .5 - col) * dx
        ys = lat - (np.arange(mask.shape[0]) * cell_step + .5 - row) * dy
        highlight = district in label_positions
        ax.contourf(xs, ys, mask, levels=[.5, 1.5], colors=[TEAL if highlight else "#DCE6E7"])
        ax.contour(xs, ys, mask, levels=[.5], colors=[TEAL if highlight else "#9DB3BA"], linewidths=.45)
        if highlight:
            r, c = np.unravel_index(distance_transform_edt(mask).argmax(), mask.shape)
            ax.annotate(district.title(), (xs[c], ys[r]), xytext=label_positions[district],
                        color=INK, fontsize=8.5, zorder=5,
                        arrowprops={"arrowstyle": "-", "color": MUTED, "lw": .7})
    ax.set(xlim=(70.43, 74.84), ylim=(32.8, 36.2), xlabel="Longitude (°E)", ylabel="Latitude (°N)")
    ax.set_aspect(1 / np.cos(np.deg2rad(34.5)))
    chart_axes(ax, "both")


temporal = year_breakdown()
district_counts = (pd.crosstab(ledger.district, ledger[DEFAULT])
                   .reindex(columns=SPLIT_ROLES, fill_value=0))
assert list(district_counts.sum()) == [929, 116, 117]

with TemporaryDirectory(dir=OUT.parent) as staging, PdfPages(
    Path(staging) / OUT.name, metadata={"Title": "AI-ForestWatch dataset and leakage audit",
                                       "Subject": "Source splits, provenance, and leakage checks"}
) as pdf:
    f = page(1,"AI-ForestWatch  /  Dataset audit","How the dataset enters the model",
             "Split the 256 × 256 source tiles first. Draw or stitch 128 × 128 windows within each role.",
             "Sources  /  Frozen split and fold manifests, source ledger, checkpoint bindings")
    for x, number, label in [( .056, len(ledger), "source tiles"),(.364,ledger.district.nunique(),"filename districts"),
                             (.67,len(bindings),"evaluations verified")]:
        f.text(x,.740,f"{number:,}",color=TEAL,weight="bold",size=31)
        f.text(x,.702,label,color=MUTED,size=11)
    steps=[("01  Archive","256 × 256 tiles with 11 image bands and a reference mask."),
           ("02  Assign roles","Each tile gets one role in a split before crops are indexed."),
           ("03  Train","Random-16 draws 128 × 128 crops from training tiles."),
           ("04  Evaluate","Use 4 quadrants or stitch 289 stride-8 windows.")]
    for i,(head,body) in enumerate(steps):
        x=.055+i*.228
        flow(f,x,.472,.204,.157,head,body)
        if i<3:
            f.text(x+.208,.536,"→",color=TEAL,size=14)
    section(f,.055,.419,"Checks on the default large dataset")
    table(f,[.055,.173,.89,.214],["Role","256 × 256 tiles","Indexed 128 × 128 windows","Source IDs in another role"],
          [["Train","929","237,824 (dense reference grid)","0"],
           ["Validation","116","116 (top-left only)","0"],
           ["Test","117","117 (top-left only)","0"]],[.21,.18,.32,.29])
    caption(f,.055,.144,"The historical validation/test index covers 25% of each tile. District holdout evaluations use separate window lists.")
    pdf.savefig(f); plt.close(f)

    f = page(2,"01  /  Published dataset","The original study used one supervised year",
             "The authors report a random 80/10/10 source-tile split across 15 study districts in 2015.",
             "Source  /  Zulfiqar et al. (2021), J. Appl. Remote Sens., §3.2.3, Table 3 and §4.2")
    f.text(.785,.037,"Read paper",color=TEAL,size=8.2,url=PAPER)
    steps=[("01  Build composites","Filter clouds and take bandwise medians on annual Landsat-8 imagery."),
           ("02  Digitize labels","Georeference 2015 Forestry Department maps and label Forest vs Non-Forest."),
           ("03  Split tiles","Assign 256 × 256 district tiles randomly to train, validation and test."),
           ("04  Use windows","Draw 128 × 128 training crops. Raster-scan at inference.")]
    for i,(head,body) in enumerate(steps):
        x=.055+i*.228
        flow(f,x,.588,.204,.162,head,body)
        if i<3:
            f.text(x+.208,.652,"→",color=TEAL,size=14)
    section(f,.055,.530,"Published supervised split")
    published_rows = [[label,f"{n:,}",f"{share}%",f"{n*PIXELS_PER_TILE*NOMINAL_KM2_PER_PIXEL:,.0f}"]
                      for label,n,share in zip(SPLIT_NAMES,[2700,338,337],[80,10,10])]
    table(f,[.055,.243,.44,.255],["2015 role","Tiles","Share","Nominal km²"],
          published_rows,[.32,.18,.16,.34])
    section(f,.55,.530,"Supervised year and mapped years")
    a=f.add_axes([.55,.278,.37,.197])
    a.scatter(YEARS,[0]*len(YEARS),s=55,color=["#A5BDC0" if year!=2015 else TEAL for year in YEARS],zorder=3)
    a.axhline(0,color="#C4D6D9")
    a.text(2015,.17,"2015 labels",color=TEAL,weight="bold",ha="center")
    a.set(xlim=(2013.6,2020.4),ylim=(-.29,.32),xticks=YEARS,yticks=[])
    chart_axes(a,None)
    caption(f,.55,.239,"2014–2020 forest maps were model outputs. Only 2015 had supervised evaluation.",44)
    caption(f,.055,.153,"Districts could span multiple roles. Table 3 gives aggregate counts. Nominal area assumes 30 m pixels. The original tile membership and district-by-role counts are unavailable for this audit.")
    pdf.savefig(f); plt.close(f)

    f = page(3,"02  /  Temporal distribution","All archived supervised tiles are tagged 2015",
             "Default large dataset by filename year. All three district holdout folds have the same year pattern.",
             "Sources  /  source_ledger.csv, year_role_distribution.csv")
    a=f.add_axes([.105,.441,.785,.277])
    current = temporal[temporal.protocol == DEFAULT]
    for i,(role,label,color) in enumerate(zip(SPLIT_ROLES,SPLIT_NAMES,SPLIT_COLORS)):
        values = current[current.role == role].set_index("filename_year").loc[YEARS,"nominal_tile_km2"]
        a.bar(np.array(YEARS)+(i-1)*.23,values,width=.22,label=label,color=color)
    a.set(xticks=YEARS,ylim=(0,60000),ylabel="Nominal tile footprint (km²)")
    a.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}"))
    chart_axes(a,"y")
    a.legend(loc="upper right",ncol=3,frameon=False)
    rows = []
    for role,label in zip(SPLIT_ROLES,SPLIT_NAMES):
        row = current[(current.role == role) & (current.filename_year == 2015)].iloc[0]
        other = current[(current.role == role) & (current.filename_year != 2015)].tiles.sum()
        rows.append([label,f"{row.tiles:,}",f"{row.nominal_tile_km2:,.1f}",
                     f"{row.nominal_known_label_km2:,.1f}",f"{other:,}"])
    table(f,[.055,.212,.89,.161],["Role","2015 tiles","2015 nominal km²","Known-label km²¹","Other-year tiles"],
          rows,[.20,.15,.23,.21,.21])
    caption(f,.055,.180,"¹ Forest + Non-Forest pixels. Nominal area sums 30 m square pixels. Unique area requires verified tile footprints.")
    caption(f,.055,.126,"All acquisition dates remain unverified. Local other-year rasters have no verified link to the supervised splits.")
    pdf.savefig(f); plt.close(f)

    f = page(4,"03  /  Spatial distribution","The default split mixes districts across roles",
             "Train and validation contain all 17 filename districts. Test contains 16. Tor Ghar has no test tile.",
             "Sources  /  source_ledger.csv, district_role_statistics.csv, local district clipping masks")
    ordered = district_counts.loc[district_counts.sum(axis=1).sort_values(ascending=False,kind="stable").index]
    a=f.add_axes([.142,.175,.355,.535])
    left=np.zeros(len(ordered),dtype=int)
    for role,label,color in zip(SPLIT_ROLES,SPLIT_NAMES,SPLIT_COLORS):
        vals=ordered[role].to_numpy()
        a.barh(range(len(ordered)),vals,left=left,label=label,color=color,height=.72)
        left+=vals
    for i,(total, (_, row)) in enumerate(zip(left,ordered.iterrows())):
        a.text(total+3,i," / ".join(str(row[r]) for r in SPLIT_ROLES),va="center",size=7.1,color=MUTED)
    a.set(yticks=range(len(ordered)),
          yticklabels=[SOURCE_LABELS.get(d,d.title()) for d in ordered.index],
          xlim=(0,245),xticks=[0,50,100,150,200],xlabel="256 × 256 source tiles")
    a.invert_yaxis()
    a.legend(ncol=3,loc="lower left",bbox_to_anchor=(-.015,1.01),frameon=False,fontsize=8)
    a.tick_params(axis="y",labelsize=8)
    chart_axes(a)
    section(f,.585,.762,"District context")
    m=f.add_axes([.589,.253,.34,.456])
    district_context(m,district_counts.index)
    caption(f,.585,.174,"Teal marks the three test districts. Exact tile locations are unavailable.",47)
    caption(f,.055,.107,"Bar-end counts are Train / Validation / Test. District names come from the tile filenames.")
    pdf.savefig(f); plt.close(f)

    f = page(5,"04  /  District holdouts","District holdout experiments test on whole districts",
             "Every archived tile in the held filename district goes to test. The other roles exclude that district.",
             "Sources  /  split_counts.csv, source_ledger.csv, frozen fold plans")
    roles = counts.pivot(index="protocol",columns="role",values="sources").reindex(columns=ROLES).fillna(0)
    matrix = roles.loc[list(NAMES)].to_numpy(dtype=int)
    a=f.add_axes([.183,.457,.741,.278])
    left=np.zeros(4)
    for i,label in enumerate(ROLE_NAMES):
        a.barh(range(4),matrix[:,i],left=left,color=COLORS[i],height=.64,label=label)
        for j,v in enumerate(matrix[:,i]):
            if v>=80:
                a.text(left[j]+v/2,j,str(v),color="white",ha="center",va="center",weight="bold")
        left+=matrix[:,i]
    a.set(yticks=range(4),yticklabels=list(NAMES.values()),xlim=(0,1175),xlabel="Source tiles assigned to a role")
    a.invert_yaxis()
    a.legend(ncol=4,loc="lower left",bbox_to_anchor=(0,1.01),frameon=False)
    chart_axes(a)
    rows=[[NAMES[k], *[str(v) if v else "—" for v in matrix[i]], str(len(ledger)-sum(matrix[i]))]
          for i,k in enumerate(NAMES)]
    table(f,[.055,.168,.89,.219],["Protocol",*ROLE_NAMES,"Unused"],rows,[.30,.13,.15,.15,.13,.14])
    caption(f,.055,.143,"The district holdout experiments reuse 51 calibration tiles from five other districts. Repeated seeds share test tiles.")
    caption(f,.055,.110,"Default and legacy split IDs are temp_split_seed42_leakfree and temp_split_seed42. Both assign the same 1,162 tiles.")
    pdf.savefig(f); plt.close(f)

    f = page(6,"05  /  Evaluation support","Hangu has less labeled Forest and more unknown area",
             "Forest prevalence uses known pixels. Unknown coverage uses all pixels.",
             "Sources  /  district_role_statistics.csv, source_ledger.csv")
    selections=[stats[(stats.protocol==k)&(stats.district=="ALL")&(stats.role=="test")].iloc[0] for k in NAMES]
    for x, title, key, color in [(.085,"Forest among known pixels","forest_fraction",TEAL),
                                 (.555,"Unknown share of the tile area","unknown",BLUE)]:
        a=f.add_axes([x,.432,.377,.285])
        values=[r[key] if key=="forest_fraction" else r.unknown/(65536*r.sources) for r in selections]
        a.bar(range(4),values,color=color,width=.59)
        a.set(ylim=(0,.37),xticks=range(4),xticklabels=["Default large", *list(NAMES.values())[1:]])
        a.tick_params(axis="x",labelsize=9)
        a.yaxis.set_major_formatter(PercentFormatter(1))
        chart_axes(a,"y")
        a.set_title(title,loc="left",fontsize=12,weight="bold",pad=12)
        for i,v in enumerate(values):
            a.text(i,v+.012,f"{v:.1%}",ha="center",size=10,weight="bold")
    table(f,[.055,.171,.89,.162],["Test set","Tiles with Forest","Known pixels","Known pixels with all bands zero"],
          [[NAMES[k],f"{r.forest_tiles}/{r.sources}",f"{r.forest+r.nonforest:,}",f"{r.known_all_zero:,}"]
           for k,r in zip(NAMES,selections)],[.25,.22,.23,.30])
    caption(f,.055,.134,"An all-Non-Forest prediction would score 95.93% accuracy on Hangu’s known pixels and detect zero Forest.")
    pdf.savefig(f); plt.close(f)

    f = page(7,"06  /  Historical leakage","Mixing split versions exposes test tiles",
             "The orange cells flag direct training exposure. Validation exposure affects model selection when that split was used.",
             "Sources  /  source_ledger.csv, historical small-to-large content matches, Docs 20 and 41")
    section(f,.055,.750,"Legacy large split × default large dataset")
    cross=pd.crosstab(ledger[LEGACY],ledger[DEFAULT]).reindex(index=SPLIT_ROLES,columns=SPLIT_ROLES,fill_value=0)
    table(f,[.055,.499,.89,.216],["Legacy role","Default train","Default validation","Default test"],
          [[label,*map(str,cross.loc[key])] for key,label in zip(SPLIT_ROLES,SPLIT_NAMES)],
          [.28,.24,.24,.24],accent={(1,3),(3,1)})
    section(f,.055,.430,"Where the 37 historical small-test tiles land in the default large dataset")
    bins=small.loc[small.small_split=="test","large_split"].value_counts().reindex(SPLIT_ROLES).tolist()
    assert sum(bins)==37
    a=f.add_axes([.055,.265,.89,.111])
    left=0
    for n,color,label in zip(bins,[ORANGE,BLUE,TEAL],["Training","Validation","Test"]):
        a.barh([0],[n],left=left,height=.65,color=color)
        a.text(left+n/2,0,f"{n}  {label}",ha="center",va="center",color="white",weight="bold")
        left+=n
    a.set_xlim(0,sum(bins)); a.axis("off")
    caption(f,.055,.213,"Seven small-test tiles appear in default large training. Thirteen more overlap its validation set. "
            "The superseded wrong-split Experiment B jobs recorded no test inference, and the 51 verified evaluations use their expected folds.")
    caption(f,.055,.133,"Model69’s training membership remains unknown.")
    pdf.savefig(f); plt.close(f)

    f = page(8,"07  /  Audit limits","Geographic provenance remains unverified",
             "Screening reduces concern about repeated imagery. It cannot establish full spatial or temporal independence.",
             "Sources  /  audit.py, screen_features.py, check_runs.py, raster_inventory.csv, audit report")
    t=table(f,[.055,.416,.89,.355],["Audit check","Coverage","Result"],
          [["Source and image hashes","1,162 tiles","0 duplicate pickles or full 11-band images"],
           ["Exact shifted overlaps","228,874 unique anchors","0 verified overlaps under screening criteria"],
           ["Approximate feature matches","1,160 tiles with features","0 eligible cross-role match candidates"],
           ["Aligned image similarity","2 flagged cross-role pairs","Full-resolution bands did not support either match"],
           ["Saved run bindings","45 district holdout + 6 follow-up","51 split, normalization and checkpoint matches"],
           ["Raster provenance","58 local TIFF headers","0 TIFF DateTime tags. No verified source footprints"]],[.24,.24,.52],9.5)
    section(f,.055,.349,"How to report the evidence")
    table(f,[.055,.155,.89,.157],["Use in the paper","What would extend the claim"],
          [["Source-disjoint filename-district holdouts","Recover the tile-origin ledger and group nearby or shared scenes"],
           ["2015-tagged supervised archive","Verify imagery/composite dates and dated reference validity"],
           ["Separate historical split results","Keep mixed-split metrics outside headline comparisons"]],[.49,.51],9.8)
    caption(f,.055,.128,"Other-year TIFFs exist. The audit found no verified link from those files to supervised tiles carrying 2015 reference labels.")
    pdf.savefig(f); plt.close(f)
    pdf.close()
    (Path(staging) / OUT.name).replace(OUT)

print(OUT)

