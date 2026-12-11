"""Sequential full-data non-Whisper experiments. Stop on any failing stage."""
import json,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'artifacts/xlsr_baselines_20261206';OUT.mkdir(exist_ok=True)
stages=[
 ('ctc_train',['xlsr_baselines.py','--kind','ctc','--epochs','16'],OUT/'ctc/complete.json'),
 ('direct_train',['xlsr_baselines.py','--kind','direct','--epochs','16'],OUT/'direct/complete.json'),
 ('llm_train',['xlsr_llm.py'],OUT/'llm/complete.json'),
 ('test_features',['xlsr_features.py','--splits','public_test','hidden_test'],ROOT/'data/xlsr_features_20261206/hidden_test_complete.json'),
 ('test_evaluation',['evaluate_xlsr.py'],ROOT/'data/xlsr_tests_20261206/complete.json')]
for name,args,done in stages:
 if done.exists():continue
 (OUT/'pipeline_status.json').write_text(json.dumps({'state':'running','stage':name,'updated_at':time.time()},indent=2),encoding='utf-8')
 print('START STAGE',name,flush=True)
 code=subprocess.call([sys.executable,str(ROOT/'experiments/recording_v2'/args[0]),*args[1:]])
 if code:
  (OUT/'pipeline_status.json').write_text(json.dumps({'state':'failed','stage':name,'exit_code':code,'updated_at':time.time()},indent=2),encoding='utf-8')
  sys.exit(code)
(OUT/'pipeline_status.json').write_text(json.dumps({'state':'complete','updated_at':time.time()},indent=2),encoding='utf-8')
print('DONE ALL NON-WHISPER EXPERIMENTS',flush=True)
