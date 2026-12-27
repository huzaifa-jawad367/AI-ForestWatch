"""Read-only training-pipeline diagnostics; never updates/saves model weights."""
from .common import *
from .inference import build, source_loader
import torch, gc


def run(out):
    import random
    from utils import encode_segmentation_target
    from model.loss import focal_loss2d
    records=read(out/'models.json')
    byid={r['model_id']:r for r in records}
    steps=[]
    for record in records:
        if record['historical']:continue
        directory=Path(record['checkpoint_path']).parent.parent
        data=csvread(directory/'optimizer_steps.csv')
        if not data:continue
        norms=np.array([float(r['preclip_grad_norm']) for r in data])
        rates=np.array([float(r['learning_rate']) for r in data])
        steps.append(dict(model_id=record['model_id'],steps_logged=len(data),
            clipping_fraction=float((norms>.5).mean()),grad_norm_median=float(np.median(norms)),
            grad_norm_p95=float(np.quantile(norms,.95)),first_lr=float(rates[0]),last_lr=float(rates[-1])))
    table(out/'pipeline_optimizer_audit.csv',steps)
    # Same eight training sources / 32 fixed quadrants for each trained model.
    names=sorted(s['source_id'] for s in csvread(out/'source_inventory.csv') if s['split']=='train')[:8]
    gradients=[];details=[]
    for model_id in ('vanilla-unet-ms-s42','unet-se-ms-s42','unet-mff-se-ms-s42','segformerb3-rgb-s42'):
        record=byid[model_id]
        assert digest(record['checkpoint_path'])==record['checkpoint_sha256']
        model=build(record);model.train()
        loader=source_loader(record,names);x,raw=next(iter(loader));x=x.cuda().float()
        target,_=encode_segmentation_target(raw.cuda(),mask_unknown_labels=True)
        gates=[];hooks=[]
        for name,module in model.named_modules():
            if 'se' in name and hasattr(module,'_scale'):
                hooks.append(module.register_forward_pre_hook(lambda m,args,n=name:gates.append(dict(
                    name=n,mean=float(m._scale(args[0]).detach().mean()),
                    min=float(m._scale(args[0]).detach().min()),max=float(m._scale(args[0]).detach().max())))))
        torch.manual_seed(42);torch.cuda.manual_seed_all(42)
        logits,prob=model(x)
        loss=focal_loss2d(logits,target,weights=record['config']['protocol_ablation']['class_weights'])
        valid=target!=-100;safe=target.masked_fill(~valid,0)
        logpt=logits.log_softmax(1).gather(1,safe[:,None]).squeeze(1)
        w=torch.tensor(record['config']['protocol_ablation']['class_weights'],device='cuda')[safe]
        explicit=(-((1-logpt.exp())**2)*logpt*w)[valid].sum()/w[valid].sum()
        torch.testing.assert_close(loss,explicit)
        loss.backward()
        for prefix in ('encoder_1','encoder_2','mff1','mff2','mff3','mff4','decoder_1','binary_last_conv','decoder'):
            params=[(n,p) for n,p in model.named_parameters() if n.split('.')[0]==prefix]
            if params:
                grad=[p.grad for n,p in params if p.grad is not None]
                gradients.append(dict(model_id=model_id,module=prefix,parameters=sum(p.numel() for n,p in params),
                    tensors=len(params),tensors_with_grad=len(grad),finite=all(bool(torch.isfinite(g).all()) for g in grad),
                    grad_l2=float(torch.sqrt(sum(g.detach().square().sum() for g in grad))) if grad else 0.))
        details.append(dict(model_id=model_id,checkpoint_sha256=record['checkpoint_sha256'],
            loss=float(loss),explicit_focal_loss=float(explicit),labelled_pixels=int(valid.sum()),
            softmax_matches=bool(torch.allclose(prob,logits.softmax(1),atol=1e-6)),
            dropout=[dict(name=n,p=m.p) for n,m in model.named_modules() if isinstance(m,torch.nn.Dropout2d)],gates=gates))
        for hook in hooks:hook.remove()
        del model,loader,x,raw,target,logits,prob,loss,explicit,logpt,w;gc.collect();torch.cuda.empty_cache()
    table(out/'pipeline_gradient_flow.csv',gradients)
    write(out/'pipeline_live_checks.json',dict(source_ids=names,mode='one train-mode forward/backward per model; no optimizer steps; checkpoint files unchanged',models=details))
    # Same numeric seed does not align initialization of shared randomly drawn
    # layers when extra modules consume the construction RNG stream.
    import run_experiment_B as b
    from model import model as architectures
    b.architecture_factories()
    initial=[]
    for model_id in ('vanilla-unet-ms-s42','unet-se-ms-s42','unet-mff-se-ms-s42'):
        random.seed(42);np.random.seed(42);torch.manual_seed(42)
        cfg=byid[model_id]['config'];model=getattr(architectures,cfg['arch']['type'])(**cfg['arch']['args'])
        hashes={n:array_hash(p.detach().numpy()) for n,p in model.named_parameters()
                if n in ('encoder_1.conv1.weight','encoder_1.conv2.weight','encoder_2.conv1.weight','encoder_2.conv2.weight','binary_last_conv.weight')}
        order=list(torch.utils.data.RandomSampler(range(128)))[:16]
        initial.append(dict(model_id=model_id,parameter_hashes=hashes,next_torch_shuffle_prefix=order))
        del model;gc.collect()
    write(out/'pipeline_initialization_pairing.json',initial)
    print('Pipeline diagnostics complete; no optimizer steps or checkpoint writes.',flush=True)


if __name__=='__main__':run(ROOT/'analysis/unified_failure_audit/20261018T204448Z')
