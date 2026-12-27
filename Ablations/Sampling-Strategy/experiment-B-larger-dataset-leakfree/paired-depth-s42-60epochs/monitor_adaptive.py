"""Eight-hour local monitor and sequential, validation-driven continuation."""
import argparse,ctypes,json,os,subprocess,sys,time
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
SCRIPT=HERE/'run_pair.py'
JOBS=['vanilla-s42','full-mff-encse-s42']

def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def atomic(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp');temp.write_text(json.dumps(value,indent=2),encoding='utf-8');os.replace(temp,path)
def alive(pid):
    kernel=ctypes.windll.kernel32
    kernel.OpenProcess.restype=ctypes.c_void_p
    handle=kernel.OpenProcess(0x1000,False,int(pid))
    if not handle:return False
    try:
        code=ctypes.c_ulong();kernel.GetExitCodeProcess(ctypes.c_void_p(handle),ctypes.byref(code));return code.value==259
    finally:kernel.CloseHandle(ctypes.c_void_p(handle))

def main(hours):
    started=time.time();deadline=started+hours*3600
    journal=HERE/'monitor_journal.jsonl'
    def status(stage,**kw):
        value=dict(stage=stage,heartbeat_unix=time.time(),started_unix=started,deadline_unix=deadline,monitor_pid=os.getpid(),**kw)
        atomic(HERE/'monitor_status.json',value)
    def event(stage,**kw):
        with journal.open('a',encoding='utf-8') as f:f.write(json.dumps(dict(stage=stage,time_unix=time.time(),**kw))+'\n')
    def execute(args,label,retry=0):
        out=HERE/(label+'-console.txt');err=HERE/(label+'-error.txt')
        with out.open('a',encoding='utf-8') as stdout,err.open('a',encoding='utf-8') as stderr:
            proc=subprocess.Popen([sys.executable,'-u',*map(str,args)],cwd=ROOT,stdout=stdout,stderr=stderr)
            event('launched',label=label,pid=proc.pid,args=list(map(str,args)))
            while proc.poll() is None:
                status(label,child_pid=proc.pid,deadline_passed=time.time()>deadline)
                time.sleep(30)
        if proc.returncode:
            event('child_failed',label=label,returncode=proc.returncode)
            if retry:return execute(args,label,retry-1)
            raise RuntimeError(f'{label} failed with exit code {proc.returncode}; see {err.name}')
        event('child_completed',label=label)
    # Wait for the current queue; never launch competing GPU work.
    restarted=False
    while True:
        suite=read(HERE/'suite_status.json');pid=int((HERE/'suite.pid').read_text().strip())
        progress={}
        for job in JOBS:
            ledger=HERE/'jobs'/job/'batch_stream.csv'
            if ledger.exists():
                # Read only the tail of the CSV so polling is cheap.
                with ledger.open('rb') as f:
                    f.seek(max(0,ledger.stat().st_size-256));last=f.read().decode().splitlines()[-1]
                progress[job]=dict(last_step=last.split(',')[0],seconds_since_update=time.time()-ledger.stat().st_mtime)
        if suite['status']=='completed' and not alive(pid):break
        if not alive(pid) and suite['status']!='completed':
            if restarted:raise RuntimeError('Original queue stopped twice; no duplicate or uncontrolled restart attempted')
            restarted=True;execute([SCRIPT,'suite'],'base-resume',retry=0);continue
        if time.time()>deadline:
            status('monitor_window_elapsed',original_queue=suite,progress=progress,training_left_running=True);return
        status('waiting_for_original_pair',original_queue=suite,progress=progress,
            possible_stall=any(v['seconds_since_update']>1200 for v in progress.values() if v['last_step']!='27900'))
        time.sleep(30)
    event('original_pair_completed')
    execute([HERE/'adaptive_analysis.py','encoder'],'deep-encoder-analysis',retry=1)
    execute([HERE/'adaptive_analysis.py','decide'],'analysis-decision')
    decision=read(HERE/'adaptive_decision.json')
    event('decision',jobs=decision['followup_jobs'],reason=decision['reason'])
    # At most two seed-42 jobs. A started job always retains its full 60-epoch
    # budget; the eight-hour window only gates launching another new job.
    for job in decision['followup_jobs']:
        if time.time()>deadline:
            status('monitor_window_elapsed',pending_job=job,decision=decision,training_left_running=False);return
        execute([HERE/'adaptive_train.py','preflight','--job',job],'preflight-'+job)
        execute([HERE/'adaptive_train.py','train','--job',job],'train-'+job,retry=1)
        execute([HERE/'adaptive_analysis.py','encoder','--followup',job],'encoder-'+job,retry=1)
        execute([HERE/'adaptive_analysis.py','report'],'report-'+job)
    status('completed',decision=decision,test_used=False)
    event('completed')

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--hours',type=float,default=8);a=parser.parse_args()
    try:main(a.hours)
    except Exception as exc:
        atomic(HERE/'monitor_status.json',dict(stage='failed',error=repr(exc),heartbeat_unix=time.time(),monitor_pid=os.getpid()))
        raise
