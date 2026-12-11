"""Freeze Validation choices before evaluating qualifying candidates on Test."""
import json,subprocess,sys
from train_basic_translation import ROOT,save,sha
base=ROOT/'artifacts/copy_translation_20261206'
assert (base/'complete.json').exists()
protocol=json.loads((base/'protocol.json').read_text('utf-8'))
selected={}
for kind in ('continued','copy'):
    path=base/kind/'selection.json'
    if not path.exists():continue
    m=json.loads(path.read_text('utf-8'))
    if m['bleu']>=protocol['control']['bleu'] and m['bleurt']>protocol['control']['bleurt']:
        selected[kind]={'validation':m,'checkpoint_sha256':sha(base/kind/'best.pt')}
record={'candidates':selected,'preferred_by_validation':max(selected,key=lambda k:selected[k]['validation']['bleurt']) if selected else None,'test_used_for_selection':False}
lock=base/'test_selection_lock.json'
if lock.exists():assert json.loads(lock.read_text('utf-8'))==record
else:save(lock,record)
for kind in selected:
    out=ROOT/f'data/{kind}_test_20261206'
    if (out/'complete.json').exists():continue
    command=[sys.executable,str(ROOT/'experiments/recording_v2/evaluate_asr_aware_test.py'),'--run',str(base/kind),'--output',str(out),'--name',f'Whisper turbo + {kind} Transformer']
    if kind=='copy':command.append('--copy')
    subprocess.run(command,check=True)
print('DONE qualifying candidates',list(selected),flush=True)
