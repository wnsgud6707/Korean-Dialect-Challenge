"""Run the ASR-aware experiment when GPU headroom permits. No other processes touched."""
import json,subprocess,sys,time
from pathlib import Path
from prepare_asr_train_shared import ROOT,OUT,gpu,sha
OUT.mkdir(exist_ok=True)
status_path=OUT/'pipeline_status.json'
def status(state,**kwargs):
    status_path.write_text(json.dumps({'state':state,'updated_at':time.time(),**kwargs},indent=2),encoding='utf-8')
status('preparing_train_asr')
code=subprocess.call([sys.executable,str(ROOT/'experiments/recording_v2/prepare_asr_train_shared.py'),'--wait','--chunk','200'])
if code:
    status('asr_failed',exit_code=code);sys.exit(code)
record=json.loads((OUT/'status.json').read_text('utf-8'))
if record['state']!='complete' or (OUT/'STOP').exists():
    status('stopped_before_training');sys.exit(0)
assert sha(OUT/'train_asr.jsonl')==record['cache_sha256']
while True:
    if (OUT/'STOP').exists():status('stopped_before_training');sys.exit(0)
    free,util=gpu()
    if free>=6144 and util<=50:break
    status('waiting_for_training_gpu',free_mib=free,utilization=util)
    print('WAIT TRAIN GPU',free,util,flush=True);time.sleep(30)
command=[sys.executable,str(ROOT/'experiments/recording_v2/train_basic_translation.py'),
         '--model','transformer','--epochs','10','--run-suffix','_asr_aware_20261204',
         '--train-asr',str(OUT/'train_asr.jsonl'),'--batch-size','8','--prediction-batch-size','8',
         '--gpu-fraction','.12','--step-sleep','.1']
status('training',command=command)
code=subprocess.call(command)
status('complete_validation' if code==0 else 'training_failed',exit_code=code,
       note='No Test tuning, no publication; existing baselines preserved.')
sys.exit(code)
