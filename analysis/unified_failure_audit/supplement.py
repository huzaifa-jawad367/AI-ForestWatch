"""Include the existing Experiment B dropout diagnostic; no new training."""
from .common import *
import ctypes,time


def main(out,wait_pid):
    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    kernel.OpenProcess.argtypes=[ctypes.c_ulong,ctypes.c_bool,ctypes.c_ulong];kernel.OpenProcess.restype=ctypes.c_void_p
    kernel.WaitForSingleObject.argtypes=[ctypes.c_void_p,ctypes.c_ulong];kernel.CloseHandle.argtypes=[ctypes.c_void_p]
    handle=kernel.OpenProcess(0x100000,False,wait_pid)
    if handle:
        try:
            while kernel.WaitForSingleObject(handle,0)==258:time.sleep(5)
        finally:kernel.CloseHandle(handle)
    from .inventory import candidates
    from utils.training_protocol import load_checkpoint
    records=read(out/'models.json');existing={r['model_id'] for r in records}
    source=next(r for r in records if r['model_id']=='unet-mff-se-ms-s42')
    inventory=csvread(out/'inventory.csv')
    for name,path,cfg,checkpoint in candidates():
        if 'dropout02' not in name or name in existing:continue
        ckpt=load_checkpoint(checkpoint,map_location='cpu')
        record=dict(source);record.update(model_id=name,config=cfg,config_path=str(path),config_sha256=digest(path),checkpoint_path=str(checkpoint),checkpoint_relative=str(checkpoint.relative_to(ROOT)),checkpoint_sha256=digest(checkpoint),epoch=ckpt.get('budget_epoch',ckpt.get('epoch')),step=ckpt.get('global_step'),completion='completed diagnostic; dropout 0.2; different regularization recipe')
        assert record['training_split_sha256']==cfg['train_data_loader']['args']['split_manifest_sha256']
        records.append(record);inventory.append({k:v for k,v in record.items() if k!='config'});existing.add(name)
    write(out/'models.json',records);table(out/'inventory.csv',inventory)
    comparisons=[]
    for a in records:
        for b in records:
            clean=not a['historical'] and not b['historical']
            comparisons.append(dict(model_a=a['model_id'],model_b=b['model_id'],same_pixels=True,same_modality=a['modality']==b['modality'],same_preprocessing=clean and a['modality']==b['modality'],matched_seed=clean and a['seed']==b['seed'],comparison='historical descriptive; exposure unknown' if not clean else 'modality confounded' if a['modality']!=b['modality'] else 'same modality; inspect architecture/recipe differences'))
    table(out/'comparability_matrix.csv',comparisons)
    from . import inference,error_overlap,dataset_audit,verification,stratify,visualize,report
    cfg=read(out/'config_resolved.yaml')
    inference.preflight(cfg,out);inference.infer(cfg,out);error_overlap.run(cfg,out);dataset_audit.run(cfg,out);verification.run(out);stratify.run(out);visualize.run(cfg,out);report.run(cfg,out)


if __name__=='__main__':
    import argparse,traceback
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--wait-pid',type=int,required=True);a=p.parse_args()
    try:main(ROOT/a.output,a.wait_pid)
    except Exception as e:status(ROOT/a.output,'failed',error=str(e));raise
