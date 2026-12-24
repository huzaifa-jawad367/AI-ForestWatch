"""Fixed-update Random-16 trainer with RNG-neutral full-source validation."""
import csv
import hashlib
import json
import math
import pickle
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.utils import clip_grad_norm_
from torch.utils.tensorboard import SummaryWriter

from model.segmentation_metrics import MaskedSegmentationMetrics
from trainer import Trainer
from utils import encode_segmentation_target
from utils.training_protocol import load_checkpoint


def digest(value):
    return hashlib.sha256(pickle.dumps(value, protocol=4)).hexdigest()


def atomic_json(path, value):
    def clean(item):
        if isinstance(item, dict):
            return {str(k): clean(v) for k, v in item.items()}
        if isinstance(item, (list, tuple)):
            return [clean(v) for v in item]
        if isinstance(item, (np.integer,)):
            return int(item)
        if isinstance(item, (np.floating, float)):
            return float(item) if math.isfinite(float(item)) else None
        return item
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(clean(value), indent=2, allow_nan=False), encoding='utf-8')
    temp.replace(path)


def append_csv(path, row, columns):
    path = Path(path)
    fresh = not path.exists()
    with path.open('a', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction='ignore')
        if fresh:
            writer.writeheader()
        writer.writerow(row)
        handle.flush()


def focal_parts(logits, target, weights, gamma=2.0):
    valid = target != -100
    safe = target.masked_fill(~valid, 0)
    logp = F.log_softmax(logits, dim=1)
    chosen = logp.gather(1, safe.unsqueeze(1)).squeeze(1)
    raw = -((1.0 - chosen.exp()) ** gamma) * chosen
    pixel_weights = weights[safe] * valid
    weighted_sum = (raw * pixel_weights).sum()
    weight_den = pixel_weights.sum()
    plain_sum = (raw * valid).sum()
    count = valid.sum()
    return weighted_sum, weight_den, plain_sum, count, raw, valid


def confusion_values(confusion):
    c = confusion.detach().cpu().to(torch.int64)
    return {'forest_tn': int(c[0, 0]), 'forest_fp': int(c[0, 1]),
            'forest_fn': int(c[1, 0]), 'forest_tp': int(c[1, 1])}


def safe_div(a, b):
    return float(a / b) if b else float('nan')


def per_class_metrics(counts):
    tn, fp, fn, tp = [int(v) for v in counts]
    p_nf, r_nf = safe_div(tn, tn+fn), safe_div(tn, tn+fp)
    p_f, r_f = safe_div(tp, tp+fp), safe_div(tp, tp+fn)
    f_nf = safe_div(2*p_nf*r_nf, p_nf+r_nf) if p_nf+r_nf else float('nan')
    f_f = safe_div(2*p_f*r_f, p_f+r_f) if p_f+r_f else float('nan')
    i_nf, i_f = safe_div(tn, tn+fp+fn), safe_div(tp, tp+fp+fn)
    return {'forest_tn':tn,'forest_fp':fp,'forest_fn':fn,'forest_tp':tp,
        'accuracy':safe_div(tn+tp,tn+fp+fn+tp),
        'precision_nonforest':p_nf,'recall_nonforest':r_nf,'f1_nonforest':f_nf,'dice_nonforest':f_nf,
        'iou_nonforest':i_nf,'precision_forest':p_f,'recall_forest':r_f,'f1_forest':f_f,
        'dice_forest':f_f,'iou_forest':i_f,'miou':(i_nf+i_f)/2}


class EarlyStepTrainer(Trainer):
    def __init__(self, model, criterion, metric_ftns, optimizer, config, device,
                 data_loader, valid_data_loader=None, test_data_loader=None, lr_scheduler=None):
        self.step_loader = data_loader
        self.step_sampler = data_loader.crop_sampler
        self.exposure_tracker = data_loader.exposure_tracker
        self.validation_data_loader = valid_data_loader
        self.schedule = list(config['experiment_A']['validation_steps'])
        self.budget_updates = int(config['experiment_A']['updates_per_budget_epoch'])
        self.max_updates = int(config['experiment_A']['max_optimizer_steps'])
        self.weights = torch.tensor(config['protocol_ablation']['class_weights'], dtype=torch.float32,
                                    device=device)
        self.class_weight_values = list(config['protocol_ablation']['class_weights'])
        self.global_step = 0
        self.crops_seen = 0
        self.source_exposures = {}
        self.elapsed_before_resume = 0.0
        self.best = {'best_val_loss': None, 'best_val_forest_iou': None, 'best_val_miou': None}
        super().__init__(model, criterion, metric_ftns, optimizer, config, device,
                         data_loader, valid_data_loader, test_data_loader, lr_scheduler)
        self.criterion = lambda logits, target: self._weighted_focal(logits, target)
        self.output_dir = Path(self.checkpoint_dir)
        self.validation_dir = self.output_dir / 'per_source_validation'
        self.validation_dir.mkdir(parents=True, exist_ok=True)
        self.started = time.perf_counter()
        self.train_rows_path = self.output_dir / 'training_steps.csv'
        self.validation_rows_path = self.output_dir / 'validation_metrics.csv'
        self.tb_writer.close()
        self.tb_writer = SummaryWriter(str(self.output_dir / 'tensorboard_logs'),
                                       purge_step=(self.global_step + 1 if config.resume else None))
        if config.resume is not None:
            ckpt = load_checkpoint(config.resume, map_location='cpu')
            state = ckpt.get('experiment_A_state')
            if not state:
                raise ValueError('Resume checkpoint lacks Experiment A step/sampler state')
            self.global_step = int(state['global_step'])
            self.crops_seen = int(state['crops_seen'])
            self.source_exposures = dict(state['source_exposures'])
            self.step_sampler.load_state_dict(state['sampler'])
            self.best = state['best']
            self.elapsed_before_resume = float(state['elapsed_seconds'])
            # Discard any telemetry rows not covered by the last atomic checkpoint.
            self._truncate_csv(self.train_rows_path, 'global_step', self.global_step)
            self._truncate_csv(self.validation_rows_path, 'global_step', self.global_step)
            self._truncate_per_source(self.global_step)
        else:
            self._write_initialization()

    def _weighted_focal(self, logits, target):
        from model.loss import focal_loss2d
        return focal_loss2d(logits, target, weights=self.class_weight_values, ignore_index=-100)

    def _write_initialization(self):
        state_hash = self._model_hash()
        expected = self.config['experiment_A'].get('expected_initial_state_sha256')
        if expected and state_hash != expected:
            raise ValueError(f'Initial model differs from prior same-architecture seed-42 initialization: {state_hash} != {expected}')
        value = {'seed': int(self.config['seed']), 'state_sha256': state_hash,
                 'matches_prior_initialization': bool(expected and state_hash == expected),
                 'prior_initial_state_sha256': expected}
        atomic_json(self.output_dir / 'initialization.json', value)

    def _model_hash(self):
        h = hashlib.sha256()
        model = self.model.module if isinstance(self.model, torch.nn.DataParallel) else self.model
        for name, tensor in model.state_dict().items():
            h.update(name.encode('utf-8'))
            h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
        return h.hexdigest()

    def _truncate_csv(self, path, step_column, max_step):
        if not path.exists(): return
        with path.open(newline='', encoding='utf-8') as f: rows=list(csv.DictReader(f))
        cols=list(rows[0]) if rows else []
        if not cols: return
        rows=[r for r in rows if int(float(r[step_column])) <= max_step]
        with path.open('w',newline='',encoding='utf-8') as f:
            writer=csv.DictWriter(f,fieldnames=cols);writer.writeheader();writer.writerows(rows)

    def _truncate_per_source(self, max_step):
        for path in self.validation_dir.glob('step_*.csv'):
            try: step=int(path.stem.split('_')[-1])
            except ValueError: continue
            if step>max_step: path.unlink()

    def _capture(self):
        return self._capture_rng_state()

    def _elapsed(self):
        return self.elapsed_before_resume + time.perf_counter() - self.started

    def _budget_epoch(self):
        return self.global_step / self.budget_updates

    def _metrics_window(self):
        return {'weighted_sum':0.0,'weight_den':0.0,'plain_sum':0.0,'valid_count':0,
                'focal_class_weighted':[0.0,0.0],'focal_class_plain':[0.0,0.0],
                'class_pixels':[0,0],'confusion':MaskedSegmentationMetrics(
                    ignore_index=-100,boundary_dilation_ratio=0.02,compute_boundary=False),
                'grad_norm_sum':0.0,'grad_norm_max':0.0,'clipped_steps':0,'steps':0,
                'data_wait_seconds':0.0,'step_seconds':0.0}

    def _record_batch(self, window, loss, weight_den, plain_sum, valid_count, raw, target, norm, wait, step_seconds):
        window['weighted_sum'] += float(loss.detach().item()) * float(weight_den.detach().item())
        window['weight_den'] += float(weight_den.detach().item())
        window['plain_sum'] += float(plain_sum.detach().item())
        window['valid_count'] += int(valid_count.detach().item())
        valid = target != -100
        for cls in (0,1):
            mask = valid & (target == cls)
            window['class_pixels'][cls] += int(mask.sum().item())
            window['focal_class_plain'][cls] += float(raw[mask].double().sum().item())
            window['focal_class_weighted'][cls] += float((raw[mask].double()*self.class_weight_values[cls]).sum().item())
        window['grad_norm_sum'] += norm
        window['grad_norm_max'] = max(window['grad_norm_max'], norm)
        window['clipped_steps'] += int(norm > self.grad_clip_max_norm)
        window['steps'] += 1
        window['data_wait_seconds'] += wait
        window['step_seconds'] += step_seconds

    def _window_metrics(self, window):
        out={'train_loss':window['weighted_sum']/max(window['weight_den'],1e-30),
             'train_common_unweighted_focal_loss':window['plain_sum']/max(window['valid_count'],1),
             'train_focal_contribution_nonforest':window['focal_class_weighted'][0]/max(window['weight_den'],1e-30),
             'train_focal_contribution_forest':window['focal_class_weighted'][1]/max(window['weight_den'],1e-30),
             'train_focal_pixels_nonforest':window['class_pixels'][0],
             'train_focal_pixels_forest':window['class_pixels'][1],
             'grad_norm_preclip_mean':window['grad_norm_sum']/max(window['steps'],1),
             'grad_norm_preclip_max':window['grad_norm_max'],
             'clipped_steps':window['clipped_steps'],
             'clipping_incidence':window['clipped_steps']/max(window['steps'],1),
             'training_samples_steps':window['steps'],
             'train_data_loader_wait_seconds':window['data_wait_seconds'],
             'train_compute_wall_seconds':window['step_seconds'],
             'train_steps_per_second':window['steps']/max(window['step_seconds'],1e-12)}
        result=window['confusion'].result()
        for key,val in result.items():
            if key not in ('boundary_radius_pixels',): out['train_minibatch_'+key]=val
        return out

    def _rng_fingerprint(self, state=None):
        state = self._capture_rng_state() if state is None else state
        h = hashlib.sha256()
        h.update(repr(state['python']).encode('utf-8'))
        np_state = state['numpy']
        h.update(str(np_state[0]).encode('utf-8'))
        h.update(np_state[1].tobytes())
        h.update(repr(np_state[2:]).encode('utf-8'))
        h.update(state['torch_cpu'].cpu().numpy().tobytes())
        for item in state.get('torch_cuda') or []:
            h.update(item.cpu().numpy().tobytes())
        return h.hexdigest()

    def _validate_full_unique_tiles(self):
        validation_started = time.perf_counter()
        rng_before=self._capture()
        hash_before=self._rng_fingerprint(rng_before)
        loader=self.validation_data_loader
        dataset=loader.dataset
        original_samples=dataset.all_images
        original_total=dataset.total_images
        paths=list(dataset.data_list)
        size=int(dataset.model_input_size)
        samples=[(path,row,col) for path in paths for row in (0,size) for col in (0,size)]
        dataset.all_images=samples
        dataset.total_images=len(samples)
        self.model.eval()
        confusion=MaskedSegmentationMetrics(ignore_index=-100,boundary_dilation_ratio=0.02,compute_boundary=False)
        total_weighted=total_weight=total_plain=0.0
        valid_pixels=ignored_pixels=0
        per_source={Path(p).name:{'confusion':torch.zeros((2,2),dtype=torch.int64),
                                  'valid':0,'ignored':0,'weighted_sum':0.0,'weight_den':0.0,
                                  'plain_sum':0.0,'forest_pixels':0,'nonforest_pixels':0} for p in paths}
        evaluated=0
        try:
            with torch.inference_mode():
                for batch_index,(data,raw_target) in enumerate(loader):
                    data=data.to(self.device,non_blocking=True)
                    raw_target=raw_target.to(self.device,non_blocking=True)
                    logits,prob=self.model(data)
                    target,mask=encode_segmentation_target(raw_target,mask_unknown_labels=True,
                        unknown_label=0,ignore_index=-100,num_classes=2)
                    weighted_sum,weight_den,plain_sum,count,raw,_=focal_parts(logits,target,self.weights)
                    total_weighted+=float(weighted_sum.item());total_weight+=float(weight_den.item())
                    total_plain+=float(plain_sum.item());valid_pixels+=int(count.item())
                    ignored_pixels+=int(target.numel()-count.item())
                    prediction=(prob[:,1] >= 0.50).to(torch.long)
                    confusion.update(prediction,target)
                    pred=prediction
                    start=batch_index*loader.batch_size
                    for j in range(data.shape[0]):
                        path=Path(samples[start+j][0]).name
                        item=per_source[path]
                        m=target[j]!=-100
                        y=target[j][m];p=pred[j][m]
                        encoded=y*2+p
                        cm=torch.bincount(encoded,minlength=4).reshape(2,2).cpu()
                        item['confusion']+=cm
                        item['valid']+=int(m.sum().item())
                        item['ignored']+=int(m.numel()-m.sum().item())
                        item['forest_pixels']+=int((y==1).sum().item())
                        item['nonforest_pixels']+=int((y==0).sum().item())
                        selected=raw[j][m]
                        selected_y=y
                        w=self.weights[selected_y]
                        item['weighted_sum']+=float((selected*w).sum().item())
                        item['weight_den']+=float(w.sum().item())
                        item['plain_sum']+=float(selected.sum().item())
                    evaluated+=data.shape[0]
        finally:
            dataset.all_images=original_samples
            dataset.total_images=original_total
            self._restore_rng_state(rng_before)
            self.model.train()
        hash_after=self._rng_fingerprint()
        if hash_before!=hash_after:
            raise RuntimeError('Validation changed the Python/NumPy/PyTorch RNG stream')
        result=confusion.result()
        result.update({'val_loss':total_weighted/max(total_weight,1e-30),
            'val_common_unweighted_focal_loss':total_plain/max(valid_pixels,1),
            'val_labelled_pixels':valid_pixels,'val_ignored_pixels':ignored_pixels,
            'val_source_tiles':len(paths),'val_crops':evaluated,
            'validation_runtime_seconds':time.perf_counter()-validation_started,
            'val_aggregation':'global unique source pixels; 4 nonoverlapping 128x128 crops per 256x256 source tile',
            'val_rng_preserved':True,'val_rng_fingerprint_before':hash_before,
            'val_rng_fingerprint_after':hash_after})
        result.update(confusion_values(confusion.confusion))
        self._write_per_source(per_source,'val')
        return result,per_source

    def _write_per_source(self, per_source, phase):
        path=self.validation_dir/f'{phase}_step_{self.global_step:05d}.csv'
        columns=['global_step','budget_epoch','source_id','valid_pixels','ignored_pixels',
            'forest_pixels','nonforest_pixels','forest_tn','forest_fp','forest_fn','forest_tp',
            'accuracy','precision_nonforest','recall_nonforest','f1_nonforest','dice_nonforest',
            'iou_nonforest','precision_forest','recall_forest','f1_forest','dice_forest',
            'iou_forest','miou','weighted_focal_loss']
        with path.open('w',newline='',encoding='utf-8') as handle:
            writer=csv.DictWriter(handle,fieldnames=columns);writer.writeheader()
            for source,stats in per_source.items():
                c=stats['confusion'].tolist()
                m=per_class_metrics([c[0][0],c[0][1],c[1][0],c[1][1]])
                writer.writerow({'global_step':self.global_step,'budget_epoch':self._budget_epoch(),
                    'source_id':source,'valid_pixels':stats['valid'],'ignored_pixels':stats['ignored'],
                    'forest_pixels':stats['forest_pixels'],'nonforest_pixels':stats['nonforest_pixels'],
                    **m,'weighted_focal_loss':stats['weighted_sum']/max(stats['weight_den'],1e-30)})

    def _log_validation(self, row, train_summary):
        step=self.global_step
        tb={k:v for k,v in row.items() if isinstance(v,(int,float)) and math.isfinite(float(v))}
        for key,value in train_summary.items():
            if isinstance(value,(int,float)) and math.isfinite(float(value)):
                tag=key.replace('train_minibatch_','train/').replace('train_','train/')
                self.tb_writer.add_scalar(tag,value,step)
        for key,value in tb.items():
            if key.startswith('val_'):
                self.tb_writer.add_scalar('val/'+key[4:],value,step)
        self.tb_writer.add_scalar('budget/epoch',self._budget_epoch(),step)
        self.tb_writer.add_scalar('train/learning_rate',self.optimizer.param_groups[0]['lr'],step)
        self.tb_writer.flush()

    def _save_best(self, criterion, value, row):
        path=self.output_dir/'checkpoints'/f'{criterion}.pth'
        path.parent.mkdir(parents=True,exist_ok=True)
        state={'arch':type(self.model).__name__,'state_dict':self.model.state_dict(),
            'epoch':int(math.ceil(self.global_step/self.budget_updates)),
            'global_step':self.global_step,'budget_epoch':self._budget_epoch(),'seed':int(self.config['seed']),
            'config':self.config.config,'git':self.config['experiment_A']['git'],
            'split_sha256':self.config['train_data_loader']['args']['split_manifest_sha256'],
            'normalization_sha256':self.config['train_data_loader']['args']['normalization_sha256'],
            'evaluation_split_hash':self.config['experiment_A']['validation_population_sha256'],
            'selection_metric':criterion,'selection_value':float(value),'selection_threshold':0.50,
            'tie_break':'strict improvement only; exact ties retain earliest global step',
            'metrics_at_selection':row,'config_sha256':self.config['experiment_A']['resolved_config_sha256'],
            'optimizer_state_included':False,'inference_checkpoint':True}
        self._atomic_torch_save(state,path)
        from hashlib import sha256
        self.best[criterion]={'value':float(value),'global_step':self.global_step,
            'budget_epoch':self._budget_epoch(),'path':str(path),'sha256':sha256(path.read_bytes()).hexdigest()}

    def _save_last(self):
        path=self.output_dir/'model_last.pth'
        state={'arch':type(self.model).__name__,'state_dict':self.model.state_dict(),
            'optimizer':self.optimizer.state_dict(),'lr_scheduler':self.lr_scheduler.state_dict(),
            'monitor_best':self.mnt_best,'epoch':int(math.ceil(self.global_step/self.budget_updates)),
            'global_step':self.global_step,'budget_epoch':self._budget_epoch(),'seed':int(self.config['seed']),
            'config':self.config.config,'rng_state':self._capture_rng_state(),'rng_state_version':1,
            'early_stop_not_improved':self.not_improved_count,'git':self.config['experiment_A']['git'],
            'split_sha256':self.config['train_data_loader']['args']['split_manifest_sha256'],
            'normalization_sha256':self.config['train_data_loader']['args']['normalization_sha256'],
            'experiment_A_state':{'global_step':self.global_step,'crops_seen':self.crops_seen,
                'source_exposures':self.source_exposures,'sampler':self.step_sampler.state_dict(),
                'best':self.best,'elapsed_seconds':self._elapsed()}}
        self._atomic_torch_save(state,path)

    def _finish_validation(self, window):
        train_summary=self._window_metrics(window)
        val,per_source=self._validate_full_unique_tiles()
        sources=self.exposure_tracker.exposures
        self.source_exposures={Path(k).name:int(v) for k,v in sources.items() if v}
        row={'run_id':self.output_dir.name,'architecture':self.config['arch']['type'],
            'seed':int(self.config['seed']),'global_step':self.global_step,
            'budget_epoch':self._budget_epoch(),'optimizer_steps':self.global_step,
            'crops_seen':self.crops_seen,'source_exposures_cumulative':sum(self.source_exposures.values()),
            'unique_training_sources_seen':len(self.source_exposures),
            'training_source_count':len(sources),'learning_rate':self.optimizer.param_groups[0]['lr'],
            'elapsed_seconds':self._elapsed(),'validation_runtime_seconds':val.get('validation_runtime_seconds'),
            'split_hash':self.config['train_data_loader']['args']['split_manifest_sha256'],
            'normalization_hash':self.config['train_data_loader']['args']['normalization_sha256'],
            'threshold':0.50,**train_summary,**val}
        append_csv(self.validation_rows_path,row,list(row))
        self._log_validation(val,train_summary)
        # The scheduler advances only at the unchanged 2,360-update budget boundary.
        if self.global_step % self.budget_updates == 0:
            self.lr_scheduler.step()
        candidates=[('best_val_loss',val['val_loss'],'min'),
                    ('best_val_forest_iou',val['iou_forest'],'max'),
                    ('best_val_miou',val['mean_iou'],'max')]
        for name,value,direction in candidates:
            prev=self.best[name]
            improved=prev is None or (value<prev['value'] if direction=='min' else value>prev['value'])
            if improved:
                self._save_best(name,value,row)
        self._save_last()
        summary={**row,'best_checkpoints':self.best,'sampler_epoch':self.step_sampler.sampling_epoch,
            'sampler_cursor':self.step_sampler.cursor,'stop_reason':None}
        atomic_json(self.output_dir/'progress.json',summary)
        self.logger.info('Full validation at step %s: loss=%.6f forest IoU=%.6f mIoU=%.6f; RNG preserved',
                         self.global_step,val['val_loss'],val['iou_forest'],val['mean_iou'])
        append_csv(self.train_rows_path,{
            'global_step':self.global_step,'budget_epoch':self._budget_epoch(),
            **{k:v for k,v in train_summary.items() if k.startswith('train_') or k.startswith('grad_') or k in ('clipped_steps','clipping_incidence')},
            'learning_rate':row['learning_rate'],'crops_seen':self.crops_seen,
            'source_exposures_cumulative':sum(self.source_exposures.values()),
            'unique_training_sources_seen':len(self.source_exposures),'elapsed_seconds':self._elapsed()},
            ['global_step','budget_epoch','train_loss','train_common_unweighted_focal_loss',
             'train_focal_contribution_nonforest','train_focal_contribution_forest',
             'train_focal_pixels_nonforest','train_focal_pixels_forest','train_minibatch_accuracy',
             'train_minibatch_precision_forest','train_minibatch_recall_forest','train_minibatch_f1_forest',
             'train_minibatch_iou_forest','train_minibatch_mean_iou','grad_norm_preclip_mean',
             'grad_norm_preclip_max','clipped_steps','clipping_incidence','train_data_loader_wait_seconds',
             'train_compute_wall_seconds','train_steps_per_second','learning_rate','crops_seen',
             'source_exposures_cumulative','unique_training_sources_seen','elapsed_seconds'])
        counts_path=self.output_dir/'source_exposure_counts.json'
        atomic_json(counts_path,{'global_step':self.global_step,'budget_epoch':self._budget_epoch(),
            'source_exposures':self.source_exposures,'source_exposures_cumulative':sum(self.source_exposures.values()),
            'unique_sources_seen':len(self.source_exposures)})
        return window

    def train(self):
        # Creating an iterator consumes a DataLoader base seed. For resume, restore
        # the checkpoint RNG after iterator construction to preserve the next draw.
        saved_rng=self._capture_rng_state() if self.config.resume is not None else None
        iterator=iter(self.data_loader)
        if saved_rng is not None: self._restore_rng_state(saved_rng)
        window=self._metrics_window()
        scheduled=set(self.schedule)
        self.model.train()
        if self.global_step in scheduled:
            scheduled.remove(self.global_step)
        while self.global_step < self.max_updates:
            wait_started=time.perf_counter()
            data,target=next(iterator)
            wait=time.perf_counter()-wait_started
            compute_started=time.perf_counter()
            data=data.to(self.device,non_blocking=True)
            target=target.to(self.device,non_blocking=True)
            self.optimizer.zero_grad(set_to_none=True)
            logits,prob=self.model(data)
            loss_target,labelled= self._prepare_target(target,prob.shape[1])
            metric_target,metric_mask=self._prepare_metric_target(target,prob.shape[1])
            loss=self.criterion(logits,loss_target)
            if not torch.isfinite(loss): raise FloatingPointError(f'Nonfinite training loss at step {self.global_step+1}')
            weighted_sum,weight_den,plain_sum,count,raw,_=focal_parts(logits,loss_target,self.weights)
            if int(labelled.sum().item())==0:
                raise RuntimeError('Random-16 yielded a crop batch without any supervised labels')
            loss.backward()
            preclip=float(clip_grad_norm_(self.model.parameters(),self.grad_clip_max_norm,error_if_nonfinite=True).item())
            clipped=preclip>self.grad_clip_max_norm
            self.optimizer.step()
            self.global_step+=1
            self.crops_seen+=int(data.shape[0])
            window['confusion'].update(prob.detach(),metric_target)
            self._record_batch(window,loss,weight_den,plain_sum,count,raw,loss_target,preclip,wait,
                               time.perf_counter()-compute_started)
            elapsed=self._elapsed()
            append_csv(self.output_dir/'optimizer_steps.csv',{
                'run_id':self.output_dir.name,'global_step':self.global_step,
                'budget_epoch':self._budget_epoch(),'epoch':int(math.ceil(self.global_step/self.budget_updates)),
                'learning_rate':self.optimizer.param_groups[0]['lr'],
                'batch_loss_weighted_focal':float(loss.detach().item()),
                'batch_common_unweighted_focal':float(plain_sum.detach().item())/max(int(count.item()),1),
                'preclip_grad_norm':preclip,'clip_threshold':self.grad_clip_max_norm,'clipped':clipped,
                'crops_this_step':int(data.shape[0]),'crops_seen':self.crops_seen,
                'source_exposures_cumulative':sum(self.exposure_tracker.exposures.values()),
                'unique_training_sources_seen':sum(v>0 for v in self.exposure_tracker.exposures.values()),
                'data_loader_wait_seconds':wait,'step_wall_seconds':time.perf_counter()-compute_started,
                'elapsed_seconds':elapsed,'scheduler_epoch_position':self.lr_scheduler.last_epoch},
                ['run_id','global_step','budget_epoch','epoch','learning_rate','batch_loss_weighted_focal',
                 'batch_common_unweighted_focal','preclip_grad_norm','clip_threshold','clipped',
                 'crops_this_step','crops_seen','source_exposures_cumulative','unique_training_sources_seen',
                 'data_loader_wait_seconds','step_wall_seconds','elapsed_seconds','scheduler_epoch_position'])
            if self.global_step in scheduled:
                window=self._finish_validation(window)
                scheduled.remove(self.global_step)
                window=self._metrics_window()
            elif self.global_step % 100 == 0:
                atomic_json(self.output_dir/'progress.json',{
                    'status':'running','global_step':self.global_step,'max_optimizer_steps':self.max_updates,
                    'budget_epoch':self._budget_epoch(),'crops_seen':self.crops_seen,
                    'source_exposures_cumulative':sum(self.exposure_tracker.exposures.values()),
                    'unique_training_sources_seen':sum(v>0 for v in self.exposure_tracker.exposures.values()),
                    'elapsed_seconds':self._elapsed(),'current_lr':self.optimizer.param_groups[0]['lr']})
        if self.max_updates not in set(self.schedule):
            window=self._finish_validation(window)
        self._write_final_summary()
        self.close_tensorboard()

    def _write_final_summary(self):
        atomic_json(self.output_dir/'training_summary.json',{
            'status':'completed','architecture':self.config['arch']['type'],'seed':int(self.config['seed']),
            'total_optimizer_steps':self.global_step,'budget_epoch':self._budget_epoch(),
            'crops_seen':self.crops_seen,'source_exposures_cumulative':sum(self.exposure_tracker.exposures.values()),
            'unique_training_sources_seen':sum(v>0 for v in self.exposure_tracker.exposures.values()),
            'runtime_seconds':self._elapsed(),'best_checkpoints':self.best,
            'last_checkpoint':str(self.output_dir/'model_last.pth'),'class_weights':self.class_weight_values,
            'validation_schedule':self.schedule,'validation_population':'unique source pixels, full validation tiles',
            'rng_preserved_during_validation':True,'test_status':'not_run_pending_final_selection'})

