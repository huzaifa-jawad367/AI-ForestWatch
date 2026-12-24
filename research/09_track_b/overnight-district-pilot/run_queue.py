"""Serial Track B district holdouts using the archived Experiment B training recipe."""
import argparse
import csv
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import pickle
import subprocess
import sys
from time import perf_counter
import traceback

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
BASE = ROOT / "Ablations/Sampling-Strategy/experiment-B-larger-dataset-leakfree"
sys.path[:0] = [str(ROOT), str(BASE), str(BASE / "diagnostics")]

DISTRICTS = ("karak", "hangu", "kohistan")
ARCHS = ("UNet", "UNetSE")
SEED = 42
EPOCHS = 60
# Separate checkpoint selection and threshold calibration by filename district.
CALIBRATION_DISTRICTS = {"abbottabad", "buner", "kohat", "mansehra", "swat"}
JOBS = [(district, arch) for district in DISTRICTS for arch in ARCHS]


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = path.with_suffix(".tmp")
    staging.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    staging.replace(path)


def region(name):
    return name.split("_2015_")[0]


def fold(district):
    return OUT / "folds" / district


def run_id(district, arch):
    return f"{district}-{arch.lower()}-ms-s{SEED}"


def prepare():
    import hashlib
    import numpy as np
    from data_loader.sliding_window_dataset import get_indices
    from utils.training_protocol import sha256_file

    original_path = BASE / "split_manifest.json"
    original = read(original_path)
    data = ROOT / original["data_dir"]
    roles = {k: v["file_ids"] for k, v in original["splits"].items()}
    audit_path = ROOT / "analysis/unified_failure_audit/20261018T204448Z/source_inventory.csv"
    with audit_path.open(newline="", encoding="utf-8-sig") as stream:
        recorded = {r["source_id"]: r for r in csv.DictReader(stream)}
    assert set(recorded) == set(original["files"])
    assert len({r["image_sha256"] for r in recorded.values()}) == len(recorded)
    for name, record in recorded.items():
        assert record["sha256"] == original["files"][name]["sha256"]

    # One pass across original training, with sufficient statistics per district.
    stats = {}
    for name in roles["train"]:
        grp = region(name)
        if grp not in stats:
            stats[grp] = [np.zeros(18), np.zeros(18), 0, np.zeros(2, dtype=np.int64)]
        a = stats[grp]
        content = (data / name).read_bytes()
        assert hashlib.sha256(content).hexdigest() == recorded[name]["sha256"]
        image, mask = pickle.loads(content, encoding="latin1")
        valid = np.isin(mask, (1, 2)) & np.isfinite(image).all(axis=2) & np.any(image != 0, axis=2)
        with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
            feat = np.nan_to_num(get_indices(image.astype(np.float32)), nan=0., posinf=0., neginf=0.)
        x = feat[valid].astype(np.float64)
        a[0] += x.sum(axis=0)
        a[1] += np.square(x).sum(axis=0)
        a[2] += len(x)
        a[3] += np.bincount(mask[valid], minlength=3)[1:3]
    plans = []
    for district in DISTRICTS:
        split = {
            "train": [x for x in roles["train"] if region(x) != district],
            "val": [x for x in roles["val"] if region(x) not in CALIBRATION_DISTRICTS | {district}],
            "test": sorted(x for x in original["files"] if region(x) == district),
        }
        calibration = [x for x in roles["val"] if region(x) in CALIBRATION_DISTRICTS]
        occupied = [set(x) for x in (*split.values(), calibration)]
        assert not any(x & y for i, x in enumerate(occupied) for y in occupied[i+1:])
        assert all(region(x) != district for x in split["train"] + split["val"] + calibration)
        assert len({recorded[x]["image_sha256"] for x in set.union(*occupied)}) == sum(map(len, occupied))
        manifest = {
            "schema_version": 1, "crop_size": 128, "data_dir": original["data_dir"],
            "source_split_sha256": sha256_file(original_path),
            "files": {x: original["files"][x] for ids in split.values() for x in ids},
            "splits": {k: {"file_ids": v, "samples": [[i,r,c] for i in range(len(v))
                       for r in (0,128) for c in (0,128)]} for k,v in split.items()},
        }
        dst = fold(district)
        mp = dst / "manifest.json"
        write(mp, manifest)
        keep = [v for k,v in stats.items() if k != district]
        n = sum(v[2] for v in keep)
        mean = sum(v[0] for v in keep)/n
        std = np.sqrt(np.maximum(sum(v[1] for v in keep)/n-mean**2, 0))
        counts = sum(v[3] for v in keep)
        assert (std > 0).all() and (counts > 0).all()
        write(dst / "normalization.json", dict(schema_version=1, split_sha256=sha256_file(mp),
              bands=list(range(1,19)), mean=mean.tolist(), std=std.tolist(), valid_pixels=n,
              population="label_1_or_2_finite_nonzero_training_pixels", std_ddof=0,
              training_files=len(split["train"]), input_clip=10.0))
        selected_rows = {k: [recorded[x] for x in ids] for k,ids in (("test",split["test"]),("calibration",calibration))}
        for rows in selected_rows.values():
            for label in ("forest_pixels","nonforest_pixels"):
                assert sum(int(row[label]) for row in rows) > 0
        plan = dict(district=district, source_counts={k:len(v) for k,v in split.items()} | {"calibration":len(calibration)},
                    calibration={x:original["files"][x]["sha256"] for x in calibration},
                    train_class_pixels=counts.tolist(), manifest_sha256=sha256_file(mp),
                    evaluation_scope="Exploratory filename-district holdout; footprint/date independence unverified")
        write(dst / "plan.json",plan)
        plans.append(plan | {"calibration":len(calibration)})
    print(json.dumps(plans,indent=2),flush=True)


def modules():
    import run_experiment_B as b
    import run_diagnostics as d
    import utils.training_protocol as protocol
    from functools import lru_cache

    # The repository opens the same immutable manifest for protocol validation
    # and each loader. Verify bytes once per subprocess, then reuse the object.
    verified = lru_cache(maxsize=8)(protocol.load_manifest)
    protocol.load_manifest = verified
    d.load_manifest = verified
    b.architecture_factories()
    return b, d


def config(district, arch, smoke=False):
    from utils.training_protocol import sha256_file
    b, d = modules()
    dst = fold(district)
    run = run_id(district,arch) + ("-smoke" if smoke else "")
    directory = OUT / "jobs" / run
    plan = read(dst / "plan.json")
    steps = 465
    schedule = [1] if smoke else list(range(steps, steps*EPOCHS+1, steps))
    c = b.make_config(arch,SEED,run,schedule[-1],schedule)
    args = c["train_data_loader"]["args"]
    args.update(split_manifest=str(dst/"manifest.json"), split_manifest_sha256=plan["manifest_sha256"],
                normalization_path=str(dst/"normalization.json"),
                normalization_sha256=sha256_file(dst/"normalization.json"))
    c["name"] = "TrackB_DistrictHoldout"
    c["trainer"]["save_dir"] = str(directory / "artifacts")
    train_count = plan["source_counts"]["train"]
    c["sampling_ablation"].update(source_tile_count=train_count,crops_per_sampling_epoch=16*train_count,
                                   history_path=str(directory/"sampling_epochs.jsonl"))
    c["experiment_A"].update(experiment_id="track-b-district-holdout",validation_population_sha256=plan["manifest_sha256"])
    c["experiment_B"].update(experiment_id="track-b-district-holdout",holdout=district)
    n0,n1 = plan["train_class_pixels"]
    c["protocol_ablation"].update(experiment="Track B district holdout",class_weights=[10.,10.*math.sqrt(n0/n1)])
    c["protocol_ablation"].pop("class_weights_sha256",None)
    b.pin_config_hash(c)
    return b,d,c,directory,run


def train_and_evaluate(district,arch,smoke=False):
    from utils.training_protocol import load_normalization, sha256_file
    from torch.utils.data import DataLoader
    import numpy as np

    b,d,c,directory,run = config(district,arch,smoke)
    write(directory/"config.json",c)
    def loader(*args,mode="train",**kwargs):
        dataset = b._ORIGINAL_LOADER(*args,mode="val" if mode=="test" else mode,**kwargs)
        if mode == "train":
            original = dataset.dataset
            original.all_images = [(path,r,col) for path in original.data_list
                                   for r in range(0,128,8) for col in range(0,128,8)]
            original.total_images = len(original.all_images)
            return b.make_loader(dataset,"random-16",seed=SEED,history=directory/"sampling_epochs.jsonl")
        return dataset
    b.module_data.Landsat8TrainDataLoader=loader
    b.train.Trainer=b.ExperimentBTrainer
    model_dir = directory/"artifacts/models"/c["name"]/arch/run
    last = model_dir/"model_last.pth"
    if not last.is_file() and model_dir.is_dir():
        # Preserve startup logs and partial outputs from an earlier failed launch.
        artifacts = directory/"artifacts"
        suffix = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        artifacts.rename(directory/f"startup-attempt-{suffix}")
    if not (model_dir/"training_summary.json").is_file():
        parser=b.ConfigParser(c,resume=str(last) if last.is_file() else None,run_id=run)
        b.train.main(parser)
    checkpoint=model_dir/"checkpoints/best_val_loss.pth"
    assert (model_dir/"training_summary.json").is_file() and checkpoint.is_file()
    if smoke:
        return
    d.config=lambda _: c
    d.HERE=directory/"evaluation"
    job=dict(run_id=run,architecture=arch,seed=SEED)
    plan=read(fold(district)/"plan.json")
    args=c["train_data_loader"]["args"]
    train_norm=load_normalization(args["normalization_path"], args["normalization_sha256"], args["split_manifest_sha256"], args["bands"])
    for name, digest in plan["calibration"].items():
        assert sha256_file(Path(args["data_dir"])/name)==digest

    for name, names in (("calibration", list(plan["calibration"])), ("test",read(fold(district)/"manifest.json")["splits"]["test"]["file_ids"])):
        paths=[str(Path(args["data_dir"])/x) for x in names]
        coords=[(path,r,col) for path in paths for r in (0,128) for col in (0,128)]
        dataset=d.BaseTrainDataset(paths,None,128,128,args["bands"],2,True,mode="test",
                                   transforms=d.ToTensor(),frozen_samples=coords,normalization=train_norm,input_clip=10.)
        dl=DataLoader(dataset,batch_size=32,shuffle=False,num_workers=0)
        result=d.evaluate(job,checkpoint,dl,name,"best_val_loss",save_maps=True)
        write(directory/"evaluation"/f"{name}.json",result)
        del dl,dataset
    from metrics import summarize
    summarize(directory,run)


def queue(queue_seed):
    status_path=OUT/("status.json" if queue_seed==42 else f"status-s{queue_seed}.json")
    if status_path.exists():
        existing=read(status_path)
        previous={row["run_id"]:row for row in existing["jobs"]}
    else:
        previous={}
    status={"stage":"preparing splits", "pid":os.getpid(), "started_utc":now(), "jobs":[previous.get(run_id(d,a),
            dict(district=d,architecture=a,run_id=run_id(d,a),state="queued")) for d,a in JOBS]}
    write(status_path,status)
    if not all((fold(d)/"plan.json").is_file() for d in DISTRICTS):
        prepare()
    status["stage"]="running"
    try:
        for row in status["jobs"]:
            name=row["run_id"]
            directory=OUT/"jobs"/name
            if (directory/"evaluation/operating_points.json").is_file():
                row["state"]="completed"
                continue
            directory.mkdir(parents=True,exist_ok=True)
            row.update(state="running",started_utc=now())
            write(status_path,status)
            start=perf_counter()
            with (directory/"console.log").open("a",encoding="utf-8") as log:
                cmd=[sys.executable,"-u",__file__,"one",row["district"],row["architecture"],"--seed",str(queue_seed)]
                proc=subprocess.run(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
            row.update(state="completed" if proc.returncode==0 and (directory/"evaluation/operating_points.json").is_file() else "failed",
                       return_code=proc.returncode,ended_utc=now(),runtime_seconds=round(perf_counter()-start,2))
            write(status_path,status)
            from metrics import collect
            collect(OUT,status)
    finally:
        status.update(stage="finished",ended_utc=now())
        write(status_path,status)
        from metrics import collect
        collect(OUT,status)


if __name__ == "__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("action",choices=["queue","prepare","one","smoke"])
    ap.add_argument("district",nargs="?",choices=DISTRICTS)
    ap.add_argument("architecture",nargs="?",choices=ARCHS)
    ap.add_argument("--seed", type=int, choices=(42,123,2024), default=42)
    cli=ap.parse_args()
    SEED = cli.seed
    os.chdir(ROOT)
    if cli.action=="queue":
        queue(SEED)
    elif cli.action=="prepare":
        prepare()
    else:
        train_and_evaluate(cli.district,cli.architecture,cli.action=="smoke")




