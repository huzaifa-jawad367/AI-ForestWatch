"""Continue the existing Experiment B queue sequentially, then build its report."""
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
QUEUE = OUT / 'queued_jobs.json'
STATUS = OUT / 'suite_status.json'


def status(state, **fields):
    payload = {'status': state, 'updated_utc': datetime.now(timezone.utc).isoformat(), **fields}
    temporary = STATUS.with_suffix('.tmp')
    temporary.write_text(json.dumps(payload, indent=2), encoding='utf-8')
    temporary.replace(STATUS)


def run(script, *args):
    command = [sys.executable, '-u', str(OUT / script), *args]
    print('Launching:', subprocess.list2cmdline(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def main():
    queue = json.loads(QUEUE.read_text(encoding='utf-8-sig'))
    for job in queue['jobs']:
        if job['status'] == 'paused_queued_by_user':
            job['status'] = 'queued'
            job.pop('pause_reason', None)
    QUEUE.write_text(json.dumps(queue, indent=2), encoding='utf-8')
    ordered = sorted(queue['jobs'], key=lambda j: (
        j['seed'] != 42,
        ('UNet', 'UNetSE', 'UNetMFFSE').index(j['architecture']),
        (42, 123, 2024).index(j['seed'])))
    for job in ordered:
        latest = json.loads(QUEUE.read_text(encoding='utf-8-sig'))
        current = next(j for j in latest['jobs'] if j['run_id'] == job['run_id'])
        if current['status'] == 'completed':
            continue
        status('running', current_job=job['run_id'])
        args = ['--architecture', job['architecture'], '--seed', str(job['seed'])]
        checkpoint = (OUT / 'jobs' / job['run_id'] / 'artifacts' / 'models' /
                      f"ExperimentB_ForestDataset1162_{job['architecture']}_MS_v3" /
                      job['architecture'] / job['run_id'] / 'model_last.pth')
        if checkpoint.exists():
            args += ['--resume', str(checkpoint)]
        run('run_experiment_B.py', *args)
        latest = json.loads(QUEUE.read_text(encoding='utf-8-sig'))
        current = next(j for j in latest['jobs'] if j['run_id'] == job['run_id'])
        if current['status'] != 'completed':
            raise RuntimeError(f"Run did not finish: {job['run_id']} ({current['status']})")
        run('build_experiment_B_report.py')
    status('evaluating')
    run('evaluate_final_test.py')
    run('benchmark_efficiency.py')
    run('build_experiment_B_report.py')
    status('completed')


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        status('failed', error=f'{type(exc).__name__}: {exc}')
        raise
