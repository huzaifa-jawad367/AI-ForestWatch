"""CLI: python -m analysis.unified_failure_audit.unified_audit all --config PATH."""
import argparse,sys,time,traceback,unittest
from pathlib import Path
from .common import *


def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['all','inventory','preflight','infer','analyze','report']);p.add_argument('--config',required=True);args=p.parse_args()
    cfg=read(args.config);cfg['_config_path']=str(Path(args.config).resolve());out=ROOT/cfg['output_dir'];out.mkdir(parents=True,exist_ok=True)
    write(out/'command.json',dict(argv=sys.argv,config_sha256=digest(args.config)))
    from . import inventory,inference
    try:
        if args.stage in ('all','inventory'):inventory.run(cfg,out)
        if args.stage in ('all','preflight'):
            from . import tests
            with (out/'test_logs.txt').open('w',encoding='utf-8') as stream:
                result=unittest.TextTestRunner(stream=stream,verbosity=2).run(unittest.defaultTestLoader.loadTestsFromModule(tests))
            if not result.wasSuccessful():raise RuntimeError('Synthetic tests failed')
            inference.preflight(cfg,out)
        if args.stage in ('all','infer'):inference.infer(cfg,out)
        if args.stage in ('all','analyze'):
            from . import error_overlap,visualize,dataset_audit,verification,stratify,summary_figures,curation,raw_inputs
            error_overlap.run(cfg,out);dataset_audit.run(cfg,out)
            verification.run(out);stratify.run(out);curation.run(out);raw_inputs.run(out);visualize.run(cfg,out);summary_figures.run(out)
        if args.stage in ('all','report'):
            from . import report
            report.run(cfg,out)
        status(out,'completed',requested_stage=args.stage)
    except Exception as e:
        status(out,'failed',requested_stage=args.stage,error=f'{type(e).__name__}: {e}')
        (out/'failure.txt').write_text(traceback.format_exc(),encoding='utf-8');raise


if __name__=='__main__':main()
