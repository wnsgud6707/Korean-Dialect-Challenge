"""Local overnight sequence; no cloud jobs, publishing, or recurring automation."""
import json,time,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'artifacts/qwen3_standardization_20261210';OUT.mkdir(exist_ok=True)
status=OUT/'pipeline_status.json'
def state(**kw):status.write_text(json.dumps(dict(updated_at=time.time(),**kw),indent=2),encoding='utf-8')
def run(stage,python,args):
    state(state='running',stage=stage);print('START',stage,flush=True)
    with (OUT/f'{stage}.log').open('a',encoding='utf-8') as log:subprocess.run([str(python),'-u',str(ROOT/'experiments/recording_v2'/args[0]),*args[1:]],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
try:
    state(state='running',stage='waiting_for_verified_model');deadline=time.time()+7200
    while not (ROOT/'data/standardization_models/qwen3_8b/receipt.json').exists():
        if time.time()>deadline:raise TimeoutError('Model download not verified in two hours; inspect download before retrying.')
        time.sleep(20)
    run('smoke',ROOT/'data/qwen3_env/Scripts/python.exe',['qwen3_standardization.py','--smoke'])
    args=['qwen3_standardization.py']
    if (OUT/'full/config.json').exists() and not (OUT/'full/complete.json').exists():args.append('--resume')
    run('train_and_predict',ROOT/'data/qwen3_env/Scripts/python.exe',args)
    run('score_and_site',ROOT/'data/semantic_evaluation_v1/venv/Scripts/python.exe',['score_qwen3.py'])
    state(state='complete');print('DONE Qwen3 evaluation and local website.',flush=True)
except Exception as e:
    old=json.loads(status.read_text('utf-8'));state(state='failed',stage=old.get('stage'),error=str(e));raise
