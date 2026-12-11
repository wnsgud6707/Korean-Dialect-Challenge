"""Reference-based semantic evaluation, local only; not S-Faithful or human accuracy."""
import os
os.environ['OMP_NUM_THREADS']='2'
os.environ['TOKENIZERS_PARALLELISM']='false'
import json, hashlib, tempfile, time
from pathlib import Path
import torch
from bleurt_pytorch import BleurtTokenizer, BleurtForSequenceClassification
torch.set_num_threads(2)
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'data/semantic_evaluation_v1'
name='lucadiliello/BLEURT-20'
revision='e22b9eb071dcb939da9fff08b20a7e746c72a830'
cache=str(ROOT/'data/metric_models')
tok=BleurtTokenizer.from_pretrained(name,revision=revision,cache_dir=cache,local_files_only=True)
device='cuda' if torch.cuda.is_available() else 'cpu'
if device=='cuda': torch.cuda.set_per_process_memory_fraction(.40)
model=BleurtForSequenceClassification.from_pretrained(name,revision=revision,cache_dir=cache,local_files_only=True).to(device).eval()
def score(pairs):
    values=[]
    for start in range(0,len(pairs),4):
        batch=pairs[start:start+4]
        inputs=tok([p[0] for p in batch],[p[1] for p in batch],padding=True,truncation=False,return_tensors='pt')
        if inputs['input_ids'].shape[1]>512: raise ValueError('Input exceeds context; no silent truncation')
        inputs={k:v.to(device) for k,v in inputs.items()}
        with torch.inference_mode(): values.extend(model(**inputs).logits.flatten().cpu().tolist())
        if start%400==0: print('scored',start,len(pairs),flush=True)
    return values
# Paired checks written before scoring. Diagnostic only, not human validation.
cases=[
('negation','어제 병원에 가지 않았습니다.','어제는 병원을 방문하지 않았습니다.','어제 병원에 갔습니다.'),
('negation','문을 열어 두지 마세요.','문을 열린 채로 두면 안 됩니다.','문을 열어 두세요.'),
('number','사과 세 개를 샀습니다.','사과를 세 개 구입했습니다.','사과 다섯 개를 샀습니다.'),
('number','회의는 오후 3시에 시작합니다.','오후 3시부터 회의가 시작됩니다.','회의는 오후 5시에 시작합니다.'),
('person','민수가 영희에게 책을 주었습니다.','민수는 영희한테 책을 건넸습니다.','영희가 민수에게 책을 주었습니다.'),
('person','어머니가 병원에 가셨습니다.','엄마가 병원을 방문하셨습니다.','아버지가 병원에 가셨습니다.'),
('time','내일 서울에 갑니다.','내일 서울로 갈 예정입니다.','어제 서울에 갔습니다.'),
('location','부산에서 기차를 탔습니다.','부산에서 열차에 탑승했습니다.','서울에서 기차를 탔습니다.'),
('omission','비가 와서 소풍을 취소했습니다.','비 때문에 소풍을 가지 않기로 했습니다.','소풍을 취소했습니다.'),
('addition','동생이 집에 왔습니다.','동생이 집으로 왔습니다.','동생이 화가 나서 집에 왔습니다.'),
('action','저녁을 먹고 약을 먹었습니다.','저녁 식사 후 약을 복용했습니다.','저녁을 먹고 약을 버렸습니다.'),
('unrelated','오늘 날씨가 매우 춥습니다.','오늘은 날이 무척 춥습니다.','오늘 점심으로 국수를 먹었습니다.')]
check_scores=score([(ref,text) for _,ref,good,bad in cases for text in (good,bad)])
checks=[dict(category=c,reference=r,paraphrase=g,altered=b,paraphrase_score=check_scores[i*2],altered_score=check_scores[i*2+1],passed=check_scores[i*2]>check_scores[i*2+1]) for i,(c,r,g,b) in enumerate(cases)]
report=dict(model=name,revision=revision,implementation='bleurt-pytorch port; not TensorFlow parity verified',device=device,batch_size=4,normalization='Raw reference and prediction, tokenizer preprocessing only',checks=checks,diagnostic_passes=sum(c['passed'] for c in checks),diagnostic_total=len(checks),limitations='Reference-based metric, not S-Faithful, not accuracy, no human validation; diagnostics are synthetic',splits={})
def read(p): return [json.loads(x) for x in p.read_text('utf-8').splitlines() if x.strip()]
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
for split in ('public','hidden'):
    base=ROOT/f'data/evaluation_joint_recording_v2_{split}'
    ap,pp=base/'private/answers.jsonl',base/'baseline_predictions.jsonl'
    a=read(ap); p=read(pp); preds={x['sample_id']:x for x in p}
    assert len(preds)==len(p)==len(a)==len({x['sample_id'] for x in a})
    assert set(preds)=={x['sample_id'] for x in a}
    assert sha(ap)==json.loads((base/'private/receipt.json').read_text('utf-8'))['answers_sha256']
    a.sort(key=lambda x:x['sample_id'])
    values=score([(x['standard'],preds[x['sample_id']]['standard_text']) for x in a])
    rows=[dict(sample_id=x['sample_id'],region=x['label'],score=v) for x,v in zip(a,values)]
    (OUT/f'bleurt_full_{split}_scores.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in rows),encoding='utf-8')
    report['splits'][split]=dict(n=len(values),mean=sum(values)/len(values),predictions_sha256=sha(pp),answers_sha256=sha(ap),per_region={r:dict(n=sum(x['region']==r for x in rows),mean=sum(x['score'] for x in rows if x['region']==r)/sum(x['region']==r for x in rows)) for r in sorted({x['region'] for x in rows})})
    (OUT/'bleurt_full_20261202.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(split,report['splits'][split]['mean'],flush=True)
print('DONE',report['diagnostic_passes'],len(checks),flush=True)
