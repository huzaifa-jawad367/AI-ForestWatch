"""Protocol diagnostics layered on the existing deterministic budget trainer."""
import json
import torch

from budget_trainer import BudgetTrainer
from model.loss import focal_loss2d


class FocalRecorder:
    def __init__(self, weights):
        self.weights = weights
        self.phase = 'train'
        self.data = {}
        self.reset('train')

    def reset(self, phase):
        self.phase = phase
        self.data[phase] = {'counts': [0, 0], 'plain': [0., 0.], 'weighted': [0., 0.]}

    def __call__(self, logits, target):
        # Retain the original corrected focal loss and weighted-mean reduction.
        loss = focal_loss2d(logits, target, weights=self.weights, ignore_index=-100)
        with torch.no_grad():
            valid = target != -100
            if valid.any():
                logp = logits.detach().log_softmax(1)
                safe = target.masked_fill(~valid, 0)
                chosen = logp.gather(1, safe.unsqueeze(1)).squeeze(1)
                focal = -(1-chosen.exp()).square()*chosen
                sums = self.data[self.phase]
                for c in (0, 1):
                    mask = valid & (target == c)
                    count = int(mask.sum().item())
                    value = float(focal[mask].double().sum().item())
                    sums['counts'][c] += count
                    sums['plain'][c] += value
                    sums['weighted'][c] += value*self.weights[c]
        return loss

    def stats(self, phase):
        d = self.data[phase]
        count = sum(d['counts'])
        denominator = sum(n*w for n,w in zip(d['counts'],self.weights))
        stats = {'common_unweighted_focal_loss': sum(d['plain'])/max(count,1),
                 'global_weighted_focal_loss': sum(d['weighted'])/max(denominator,1)}
        for c, name in enumerate(('non_forest','forest')):
            stats[f'focal_mean_{name}'] = d['plain'][c]/max(d['counts'][c],1)
            stats[f'focal_unweighted_contribution_{name}'] = d['plain'][c]/max(count,1)
            stats[f'focal_weighted_contribution_{name}'] = d['weighted'][c]/max(denominator,1)
            stats[f'focal_pixels_{name}'] = d['counts'][c]
        return stats


class ProtocolTrainer(BudgetTrainer):
    def __init__(self, *args, **kwargs):
        self.focal = FocalRecorder(kwargs['config']['protocol_ablation']['class_weights'])
        args = list(args)
        args[1] = self.focal
        super().__init__(*args, **kwargs)

    def _valid_epoch(self, loader):
        previous = self.focal.phase
        self.focal.reset('val')
        result = super()._valid_epoch(loader)
        result.update(self.focal.stats('val'))
        self.focal.phase = previous
        return result

    def _train_epoch(self, epoch):
        self.focal.reset('train')
        log = super()._train_epoch(epoch)
        stats = self.focal.stats('train')
        log.update(stats)
        self.last_row.update({'train_'+k:v for k,v in stats.items()})
        self.last_row['gap_common_unweighted_focal_loss'] = (
            self.last_row['val_common_unweighted_focal_loss']-
            self.last_row['train_common_unweighted_focal_loss'])
        path = self.checkpoint_dir/'metrics.jsonl'
        rows = path.read_text().splitlines()
        rows[-1] = json.dumps(self.last_row, allow_nan=False)
        temporary = path.with_suffix('.jsonl.tmp')
        temporary.write_text('\n'.join(rows)+'\n')
        temporary.replace(path)
        for k,v in stats.items():
            self.tb_writer.add_scalar('train/'+k,v,self.total_optimizer_steps)
            self._write_to_log(f'    {k}: {v}')
        self.tb_writer.flush()
        return log

    def _final_evaluation(self, epoch):
        # The suite performs test evaluations only after both decisions freeze.
        self._write_summary('completed')

    def train(self):
        if self.config.resume is not None and (
            self.not_improved_count >= self.early_stop or self.start_epoch > self.epochs
        ):
            self._final_evaluation(self.start_epoch-1)
            self.close_tensorboard()
        else:
            super().train()
