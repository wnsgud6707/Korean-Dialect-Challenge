"""Sequential training, held-out evaluation and local website update."""
import json,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
status=ROOT/'artifacts/xlsr_baselines_20261206/conformer_pipeline_status.json'
stages=[('ctc',['xlsr_baselines.py','--kind','ctc','--conformer','--epochs','16']),('direct',['xlsr_baselines.py','--kind','direct','--conformer','--epochs','16']),('test_evaluation',['evaluate_xlsr.py','--conformer'])]
for name,args in stages:
    status.write_text(json.dumps({'state':'running','stage':name,'updated_at':time.time()},indent=2),encoding='utf-8')
    print('START',name,flush=True)
    with (status.parent/f'conformer_{name}.log').open('w',encoding='utf-8') as log:
        code=subprocess.call([sys.executable,'-u',str(ROOT/'experiments/recording_v2'/args[0]),*args[1:]],stdout=log,stderr=subprocess.STDOUT,cwd=ROOT)
    if code:
        status.write_text(json.dumps({'state':'failed','stage':name,'exit_code':code},indent=2),encoding='utf-8');sys.exit(code)
status.write_text(json.dumps({'state':'complete','updated_at':time.time()},indent=2),encoding='utf-8')
print('DONE Conformer training, both Tests and website checks.',flush=True)
