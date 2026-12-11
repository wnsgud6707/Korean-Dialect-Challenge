"""One GPU worker, persistent logs, restartable queue; never publishes."""
import json, os, subprocess, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(Path(__file__).parent))
from train_convergence import REGISTRY,OUT,atomic_json

def main():
    OUT.mkdir(exist_ok=True)
    # Exclusive lock prevents accidentally running two copies after a restart.
    import msvcrt
    lock=(OUT/'queue.lock').open('a+b');lock.seek(0);lock.write(b'0');lock.flush();lock.seek(0)
    msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    env=os.environ.copy();env['PYTHONUTF8']='1';env['TOKENIZERS_PARALLELISM']='false'
    jobs=[]
    for key in REGISTRY:
        python=ROOT/('data/qwen3_env/Scripts/python.exe' if key=='qwen3_lora' else 'data/semantic_evaluation_v1/venv/Scripts/python.exe')
        for smoke in (True,False):
            label=key+('_smoke' if smoke else '')
            folder=OUT/label
            if (folder/'complete.json').exists():continue
            job={'model':key,'stage':'smoke' if smoke else 'train','started_unix':time.time()};jobs.append(job)
            atomic_json(OUT/'queue_status.json',{'pid':os.getpid(),'current':job,'jobs':jobs,'state':'running'})
            with (OUT/(label+'.log')).open('a',encoding='utf-8') as log:
                command=[str(python),str(Path(__file__).with_name('train_convergence.py')),'--model',key]+(['--smoke'] if smoke else [])
                rc=subprocess.run(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT).returncode
            job.update(returncode=rc,finished_unix=time.time())
            if rc:
                atomic_json(OUT/'queue_status.json',{'pid':os.getpid(),'current':job,'jobs':jobs,'state':'failed','log':str(OUT/(label+'.log'))})
                raise RuntimeError(f'{label} failed; inspect log and rerun queue to resume')
    atomic_json(OUT/'queue_status.json',{'pid':os.getpid(),'jobs':jobs,'state':'training_complete_evaluation_pending'})

if __name__=='__main__':main()
