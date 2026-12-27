"""Isolated follow-up runtime; never edits the active original pair runner."""
import argparse,copy,gc,importlib.util,shutil,sys
from pathlib import Path
import run_pair as original

HERE=original.HERE
FOLLOW=HERE/'adaptive-followups'
ALLOWED=['residual-full-mff-encse-s42','se-only-s42','full-mff-only-s42']

def runtime():
    FOLLOW.mkdir(exist_ok=True)
    # initialize() writes pairing evidence under jobs even for isolated smokes.
    for job in ALLOWED:(FOLLOW/'jobs'/job).mkdir(parents=True,exist_ok=True)
    source=Path(original.__file__).read_text(encoding='utf-8')
    replacements={
        'EXP=HERE.parent':'EXP=HERE.parents[1]',
        "for name in ['mff1','mff2','mff3','mff4'] if self.job!='vanilla-s42' else":"for name in ['mff1','mff2','mff3','mff4'] if hasattr(self.model,'mff1') else",
        "cases=['baseline','decoder_4'] if self.job=='vanilla-s42' else":"cases=['baseline','decoder_4'] if not hasattr(self.model,'mff1') else",
    }
    for before,after in replacements.items():
        assert source.count(before)==1,before
        source=source.replace(before,after)
    path=FOLLOW/'paired_runtime.py'
    if path.exists():assert path.read_text(encoding='utf-8')==source,'Follow-up runtime changed after preparation'
    else:path.write_text(source,encoding='utf-8')
    for src,dst in [(HERE/'canonical_initial_state.pth',FOLLOW/'canonical_initial_state.pth'),
        (HERE/'jobs/vanilla-s42/batch_stream.csv',FOLLOW/'jobs/vanilla-s42/batch_stream.csv')]:
        dst.parent.mkdir(parents=True,exist_ok=True)
        if dst.exists():assert original.sha256_file(src)==original.sha256_file(dst)
        else:shutil.copyfile(src,dst)
    spec=importlib.util.spec_from_file_location('adaptive_paired_runtime',path)
    q=importlib.util.module_from_spec(spec);sys.modules[spec.name]=q;spec.loader.exec_module(q)
    configure=q.configure
    def follow_config(job,smoke=False):
        assert job in ALLOWED
        cfg=configure(job,smoke)
        if job=='se-only-s42':architecture=q.architecture(mff=False,se=True,full=False)
        elif job=='full-mff-only-s42':architecture=q.architecture(mff=True,se=False,full=True)
        else:architecture=q.architecture(mff=True,se=True,full=True,residual=True)
        cfg['arch']['args']=architecture
        cfg['name']='PairedDepth60_Followups'
        cfg['paired_depth'].update(followup=True,decision_file=str(HERE/'adaptive_decision.json'),
            variant=job,reference_batches=str(HERE/'jobs/vanilla-s42/batch_stream.csv'),
            residual_fusion=job.startswith('residual'),full_width=architecture['full_width'],encoder_se_only=True)
        q.b.pin_config_hash(cfg)
        return cfg
    q.configure=follow_config
    from adaptive_analysis import render
    q.report=render
    return q

def preflight(job):
    q=runtime()
    # Actual batch-32 forward/backward, telemetry and full validation; isolated
    # smoke artifacts never contribute to the full run's 27,900 updates.
    q.one(job,smoke=True)
    q.atomic_json(FOLLOW/('preflight-'+job+'.json'),dict(status='passed',variant=job,
        batch_size=32,precision='fp32',backward_and_validation=True,shared_initialization=True,
        canonical_sha256=q.sha256_file(FOLLOW/'canonical_initial_state.pth')))

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('action',choices=['prepare','preflight','train']);ap.add_argument('--job',choices=ALLOWED);a=ap.parse_args()
    if a.action=='prepare':runtime()
    elif a.action=='preflight':preflight(a.job)
    else:
        q=runtime();assert q.read(FOLLOW/('preflight-'+a.job+'.json'))['status']=='passed'
        q.one(a.job)
