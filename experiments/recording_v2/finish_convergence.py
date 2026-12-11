"""Wait for the serial training worker, then serially evaluate and update locally."""
import argparse,json,subprocess,sys,time,os
from train_convergence import ROOT,OUT,REGISTRY,atomic_json

def main():
    p=argparse.ArgumentParser();p.add_argument('--wait',action='store_true');a=p.parse_args()
    OUT.mkdir(exist_ok=True)
    import msvcrt
    lock=(OUT/'finalizer.lock').open('a+b');lock.seek(0);lock.write(b'0');lock.flush();lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    while a.wait:
        path=OUT/'queue_status.json'
        state=json.loads(path.read_text('utf-8')) if path.exists() else {}
        if state.get('state')=='failed':raise RuntimeError('Training queue failed; inspect queue_status.json')
        if state.get('state')=='training_complete_evaluation_pending':break
        time.sleep(30)
    assert all((OUT/key/'complete.json').exists() for key in REGISTRY)
    env=os.environ.copy();env['PYTHONUTF8']='1';env['TOKENIZERS_PARALLELISM']='false'
    metric_python=ROOT/'data/semantic_evaluation_v1/venv/Scripts/python.exe'
    for key in REGISTRY:
        for stage in ('predict','score'):
            atomic_json(OUT/'evaluation_status.json',{'state':'running','model':key,'stage':stage,'pid':os.getpid()})
            python=ROOT/'data/qwen3_env/Scripts/python.exe' if key=='qwen3_lora' and stage=='predict' else metric_python
            command=[str(python),'experiments/recording_v2/evaluate_convergence.py','--model',key]+(['--score'] if stage=='score' else [])
            with (OUT/f'{key}_{stage}.log').open('a',encoding='utf-8') as log:
                subprocess.run(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        subprocess.run([str(metric_python),'experiments/recording_v2/update_site_convergence.py'],cwd=ROOT,env=env,check=True)
        subprocess.run(['node','scripts/reporting/check_test_leaderboard.cjs','data/convergence_test_20261210/combined_leaderboard.json'],cwd=ROOT,env=env,check=True)
    atomic_json(OUT/'evaluation_status.json',{'state':'complete','local_html_updated':True,'git_upload':False})

if __name__=='__main__':main()
