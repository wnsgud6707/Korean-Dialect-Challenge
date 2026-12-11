import json,time,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'artifacts/translation_trends_20261209';OUT.mkdir(exist_ok=True)
status=OUT/'pipeline_status.json'
def state(**kwargs):status.write_text(json.dumps(dict(updated_at=time.time(),**kwargs),indent=2),encoding='utf-8')
def run(name,args):
    state(state='running',stage=name);print('START',name,flush=True)
    with (OUT/(name+'.log')).open('a',encoding='utf-8') as log:
        subprocess.run([sys.executable,'-u',str(ROOT/'experiments/recording_v2'/args[0]),*args[1:]],check=True,stdout=log,stderr=subprocess.STDOUT,cwd=ROOT)
try:
    # Feature producer is already running in its own exec session. Do not duplicate GPU work.
    state(state='running',stage='waiting_for_train_validation_features');deadline=time.time()+4*3600
    while not all((ROOT/f'data/translation_features_20261209/{s}_complete.json').exists() for s in ['train','validation']):
        if time.time()>deadline:raise TimeoutError('Feature extraction did not finish within four hours; inspect producer before retrying.')
        time.sleep(30)
    kinds=['mel_conformer','whisper_conformer','joint_asr_st','audio_text']
    for kind in kinds:run('smoke_'+kind,['translation_trends.py','--kind',kind,'--smoke','--epochs','1'])
    for kind in kinds:run('train_'+kind,['translation_trends.py','--kind',kind,'--epochs','16'])
    run('test_features',['translation_features.py','--splits','public_test','hidden_test'])
    run('test_evaluation',['evaluate_translation_trends.py'])
    state(state='complete');print('DONE all four translation experiments and local site checks.',flush=True)
except Exception as e:
    previous=json.loads(status.read_text('utf-8'));state(state='failed',stage=previous.get('stage'),error=str(e));raise
