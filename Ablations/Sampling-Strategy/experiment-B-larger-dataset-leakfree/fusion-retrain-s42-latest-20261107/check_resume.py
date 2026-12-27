"""Check optimizer/scheduler trajectory equivalence across a validation save."""
import copy
import torch
import run_suite as q

def check(family):
    def fresh():
        torch.manual_seed(42)
        model=torch.nn.Linear(3,2)
        opt=torch.optim.AdamW([dict(params=[model.weight],lr=2e-5),dict(params=[model.bias],lr=2e-4)],weight_decay=.01)
        scheduler=q.StepWarmup(opt,total_steps=q.STEPS,warmup_ratio=.05) if family=='segformer' else torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=60,eta_min=1e-6)
        return model,opt,scheduler
    x=torch.tensor([[1.,2.,3.],[-1.,1.,.5]])
    def update(model,opt,scheduler):
        opt.zero_grad();loss=model(x).square().mean();loss.backward();opt.step();scheduler.step()
    full,fo,fs=fresh()
    for _ in range(3):update(full,fo,fs)
    part,po,ps=fresh();update(part,po,ps)
    if family=='segformer':ps.validation_hold=True
    state=copy.deepcopy(dict(model=part.state_dict(),optimizer=po.state_dict(),scheduler=ps.state_dict()))
    if family=='segformer':
        assert 'validation_hold' not in state['scheduler']
        before=ps.last_epoch;ps.step();assert ps.last_epoch==before
    resumed,ro,rs=fresh();resumed.load_state_dict(state['model']);ro.load_state_dict(state['optimizer']);rs.load_state_dict(state['scheduler'])
    assert not getattr(rs,'validation_hold',False)
    for _ in range(2):update(resumed,ro,rs)
    for k,v in full.state_dict().items():torch.testing.assert_close(v,resumed.state_dict()[k],rtol=0,atol=0)
    assert fo.param_groups[0]['lr']==ro.param_groups[0]['lr'] and fs.last_epoch==rs.last_epoch==3
    for key,value in fo.state_dict()['state'].items():
        for name,tensor in value.items():torch.testing.assert_close(tensor,ro.state_dict()['state'][key][name],rtol=0,atol=0)
    return dict(passed=True,weights_equal=True,adamw_moments_equal=True,learning_rates_equal=True,scheduler_position=3,transient_validation_flag_not_restored=True)

if __name__=='__main__':
    results={family:check(family) for family in ['unet','segformer']}
    q.write(q.HERE/'scheduler_resume_equivalence.json',results)
    print(results,flush=True)
