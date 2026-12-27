"""Evaluate selected Experiment A and prior checkpoints on unique tile pixels."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import data_loader.data_loaders as module_data
import model.model as module_arch
from utils import encode_segmentation_target
from utils.training_protocol import load_checkpoint


def evaluate_checkpoint(checkpoint_path: Path, split: str, device: torch.device):
    from model.segmentation_metrics import MaskedSegmentationMetrics
    ckpt = load_checkpoint(checkpoint_path, map_location='cpu')
    cfg = ckpt['config']
    loader_args = dict(cfg['train_data_loader']['args'])
    loader = getattr(module_data, cfg['train_data_loader']['type'])(**loader_args, mode=split)
    dataset = loader.dataset
    originals, total = dataset.all_images, dataset.total_images
    paths = list(dataset.data_list)
    size = int(dataset.model_input_size)
    samples = [(p, r, c) for p in paths for r in (0, size) for c in (0, size)]
    dataset.all_images, dataset.total_images = samples, len(samples)
    model = getattr(module_arch, cfg['arch']['type'])(**cfg['arch']['args']).to(device)
    model.load_state_dict(ckpt['state_dict'], strict=True)
    model.eval()
    weights = torch.tensor(cfg['protocol_ablation']['class_weights'], device=device)
    confusion = torch.zeros((2, 2), dtype=torch.int64)
    metrics = MaskedSegmentationMetrics(ignore_index=-100, compute_boundary=False)
    loss_num = loss_den = plain_num = 0.0
    valid_total = ignored_total = 0
    tiles = {Path(p).name: {'confusion': torch.zeros((2,2),dtype=torch.int64),
        'valid': 0, 'ignored': 0, 'loss_num': 0.0, 'loss_den': 0.0,
        'forest_pixels': 0, 'nonforest_pixels': 0} for p in paths}
    try:
        with torch.inference_mode():
            for batch_idx, (x, raw) in enumerate(loader):
                x, raw = x.to(device), raw.to(device)
                logits, prob = model(x)
                target, _ = encode_segmentation_target(raw, mask_unknown_labels=True,
                    unknown_label=0, ignore_index=-100, num_classes=2)
                valid = target != -100
                safe = target.masked_fill(~valid, 0)
                logp = F.log_softmax(logits, dim=1)
                chosen = logp.gather(1, safe.unsqueeze(1)).squeeze(1)
                raw_loss = -((1.0-chosen.exp())**2)*chosen
                w = weights[safe] * valid
                loss_num += float((raw_loss*w).sum().item())
                loss_den += float(w.sum().item())
                plain_num += float((raw_loss*valid).sum().item())
                valid_total += int(valid.sum().item())
                ignored_total += int((~valid).sum().item())
                pred = (prob[:,1] >= 0.5).long()
                metrics.update(pred, target)
                start = batch_idx * loader.batch_size
                for j in range(x.shape[0]):
                    y, p = target[j], pred[j]
                    m = y != -100
                    encoded = y[m]*2 + p[m]
                    cm = torch.bincount(encoded, minlength=4).reshape(2,2).cpu()
                    confusion += cm
                    source = Path(samples[start+j][0]).name
                    tile = tiles[source]
                    tile['confusion'] += cm
                    tile['valid'] += int(m.sum().item())
                    tile['ignored'] += int((~m).sum().item())
                    tile['forest_pixels'] += int((y[m] == 1).sum().item())
                    tile['nonforest_pixels'] += int((y[m] == 0).sum().item())
                    tile['loss_num'] += float((raw_loss[j][m]*weights[target[j][m]]).sum().item())
                    tile['loss_den'] += float(weights[target[j][m]].sum().item())
    finally:
        dataset.all_images, dataset.total_images = originals, total
    result = metrics.result()
    result.update({'loss': loss_num/max(loss_den,1e-30),
        'common_unweighted_focal_loss': plain_num/max(valid_total,1),
        'labelled_pixels': valid_total, 'ignored_pixels': ignored_total,
        'source_tiles': len(paths), 'crops': len(samples),
        'aggregation': 'global unique source pixels; four nonoverlapping quadrants per tile',
        'tn': int(confusion[0,0]), 'fp': int(confusion[0,1]),
        'fn': int(confusion[1,0]), 'tp': int(confusion[1,1])})
    tile_rows = []
    for source, data in tiles.items():
        cm = data['confusion']
        vals = confusion_metrics(cm)
        tile_rows.append({'split':split, 'source_id':source, 'valid_pixels':data['valid'],
            'ignored_pixels':data['ignored'], 'forest_pixels':data['forest_pixels'],
            'nonforest_pixels':data['nonforest_pixels'],
            'loss':data['loss_num']/max(data['loss_den'],1e-30), **vals})
    return result, tile_rows


def confusion_metrics(c):
    tn, fp, fn, tp = map(int, (c[0,0], c[0,1], c[1,0], c[1,1]))
    div = lambda a,b: a/b if b else float('nan')
    p0,r0 = div(tn,tn+fn),div(tn,tn+fp)
    p1,r1 = div(tp,tp+fp),div(tp,tp+fn)
    f0,f1=div(2*p0*r0,p0+r0),div(2*p1*r1,p1+r1)
    i0,i1=div(tn,tn+fp+fn),div(tp,tp+fp+fn)
    finite_ious=[v for v in (i0,i1) if v==v]
    return {'tn':tn,'fp':fp,'fn':fn,'tp':tp,'accuracy':div(tn+tp,tn+fp+fn+tp),
        'precision_nonforest':p0,'recall_nonforest':r0,'f1_nonforest':f0,'iou_nonforest':i0,
        'precision_forest':p1,'recall_forest':r1,'f1_forest':f1,'iou_forest':i1,
        'mean_iou':sum(finite_ious)/len(finite_ious) if finite_ious else float('nan')}


def main():
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument('--split',choices=['val','test'],required=True)
    ap.add_argument('--output',required=True)
    args=ap.parse_args()
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    device=torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    models=[]
    for run in ('vanilla-unet-ms-s42','unet-mff-se-ms-s42'):
        run_dir=OUT/run
        ckpt_dir=run_dir/'artifacts/models'/('ExperimentA_Landsat8_UNet_MS_v3/UNet' if run.startswith('vanilla') else 'Landsat8_UNetMFFSE_MS_v3/UNetMFFSE')
        # The standard ConfigParser model directory contains the run ID beneath architecture.
        ckpt_dir=next((run_dir/'artifacts/models').glob('*/ */ *')) if False else ckpt_dir
        if run.startswith('vanilla'):
            ckpt_dir=run_dir/'artifacts/models/ExperimentA_Landsat8_UNet_MS_v3/UNet'/run
        else:
            ckpt_dir=run_dir/'artifacts/models/ExperimentA_Landsat8_UNetMFFSE_MS_v3/UNetMFFSE'/run
        for criterion in ('best_val_loss','best_val_forest_iou','best_val_miou'):
            models.append((run,criterion,ckpt_dir/'checkpoints'/f'{criterion}.pth'))
    # Prior frozen-protocol checkpoints are validation-only comparisons. Their dense
    # sampling history is explicitly not treated as matched to the Random-16 runs.
    prior_paths=[
        ('prior-W1-vanilla-dense',ROOT/'Ablations/Sampling-Strategy/protocol-lr-weighting-p10/jobs/weighting-W1/models/Landsat8_UNet_MS_v3/UNet/unet_ms_s42/model_best.pth'),
        ('prior-MFFSE-s42-dense',ROOT/'Ablations/Sampling-Strategy/architecture-ms-final/jobs/mffse-s42/models/Landsat8_UNetMFFSE_MS_v3/UNetMFFSE/s42/model_best.pth')]
    if args.split=='val': models.extend((name,'prior_best',path) for name,path in prior_paths)
    results=[]; all_tiles=[]
    for run,criterion,path in models:
        print(f'Evaluating {run} {criterion} on unique-pixel {args.split}: {path}',flush=True)
        metric,tiles=evaluate_checkpoint(path,args.split,device)
        ckpt=load_checkpoint(path,map_location='cpu')
        row={'run_id':run,'checkpoint_policy':criterion,'checkpoint_path':str(path),
            'checkpoint_sha256':__import__('hashlib').sha256(path.read_bytes()).hexdigest(),
            'global_step':ckpt.get('global_step'),'budget_epoch':ckpt.get('budget_epoch'),
            'checkpoint_epoch':ckpt.get('epoch'),
            'selection_metric':ckpt.get('selection_metric'),'selection_value':ckpt.get('selection_value'),
            'split':args.split,'threshold':0.5,**metric}
        results.append(row)
        for tile in tiles: all_tiles.append({'run_id':run,'checkpoint_policy':criterion,**tile})
    write_csv(out/f'{args.split}_results.csv',results)
    write_csv(out/f'{args.split}_per_tile.csv',all_tiles)
    print(f'Wrote {len(results)} evaluations to {out}',flush=True)


def write_csv(path,rows):
    if not rows:return
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=keys,extrasaction='ignore');w.writeheader();w.writerows(rows)


if __name__=='__main__':main()
