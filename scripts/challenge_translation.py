"""Score submitted standard text with the leaderboard BLEU/BLEURT protocol.

Answers stay with the organizer. This tool does not execute submitted models.
"""
import argparse,json,sys
from pathlib import Path
from baseline_data import ROOT,digest
from challenge_v2 import score_joint
sys.path.insert(0,str(ROOT/'experiments/standardization_v1'))
from text_metrics import normalize

def corpus_bleu(references,hypotheses):
    from sacrebleu.metrics import BLEU
    if len(references)!=len(hypotheses) or not references:raise ValueError('Nonempty aligned texts required')
    return BLEU(tokenize='none',smooth_method='exp',effective_order=False).corpus_score(
        [normalize(x) for x in hypotheses],[[normalize(x) for x in references]]).score

def score_translation(answers,predictions,bleurt=False,device='cpu',cache=None):
    result=score_joint(answers,predictions)  # strict schema/IDs/labels + legacy diagnostics
    by_id={r['sample_id']:r for r in predictions}
    refs=[r['standard'] for r in answers];hyps=[by_id[r['sample_id']]['standard_text'] for r in answers]
    values=None
    if bleurt:
        import torch
        from bleurt_pytorch import BleurtTokenizer,BleurtForSequenceClassification
        name='lucadiliello/BLEURT-20';revision='e22b9eb071dcb939da9fff08b20a7e746c72a830'
        tok=BleurtTokenizer.from_pretrained(name,revision=revision,cache_dir=cache)
        model=BleurtForSequenceClassification.from_pretrained(name,revision=revision,cache_dir=cache).to(device).eval()
        values=[]
        for i in range(0,len(refs),8):
            batch=tok(refs[i:i+8],hyps[i:i+8],padding=True,truncation=False,return_tensors='pt')
            if batch['input_ids'].shape[1]>512:raise ValueError('BLEURT input exceeds 512 tokens; no silent truncation')
            with torch.inference_mode():values.extend(model(**{k:v.to(device) for k,v in batch.items()}).logits.flatten().cpu().tolist())
        result['bleurt_protocol']={'model':name,'revision':revision,'port':'bleurt-pytorch==0.0.1','batch':8,'truncation':False}
    def metric(indices):
        return {'n':len(indices),'bleu':corpus_bleu([refs[i] for i in indices],[hyps[i] for i in indices]),
                'bleurt':sum(values[i] for i in indices)/len(indices) if values is not None else None}
    result['translation']=metric(list(range(len(answers))))
    result['translation_per_region']={label:metric([i for i,r in enumerate(answers) if r['label']==label]) for label in sorted({r['label'] for r in answers})}
    result['ranking']={'classification':'macro_f1 descending','translation':'bleu descending','bleurt':'reference only','cer_wer':'diagnostic only'}
    result['bleu_protocol']={'sacrebleu':'2.6.0','tokenize':'none','smooth':'exp','effective_order':False,'normalization':'text_metrics.normalize; NFC, alphanumeric/space, whitespace collapse'}
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--evaluation',type=Path,required=True);p.add_argument('--predictions',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--bleurt',action='store_true');p.add_argument('--device',default='cpu');p.add_argument('--cache-dir');a=p.parse_args()
    receipt=json.loads((a.evaluation/'private/receipt.json').read_text('utf-8'))
    if receipt['task']!='joint-recording-v2':raise ValueError('Wrong evaluation task')
    for path,key in [('private/answers.jsonl','answers_sha256'),('inputs/inputs.jsonl','inputs_sha256')]:
        if digest(a.evaluation/path)!=receipt[key]:raise ValueError('Evaluation metadata changed')
    read=lambda path:[json.loads(line) for line in path.read_text('utf-8').splitlines() if line.strip()]
    result=score_translation(read(a.evaluation/'private/answers.jsonl'),read(a.predictions),a.bleurt,a.device,a.cache_dir)
    result.update(split=receipt['split'],predictions_sha256=digest(a.predictions),answers_sha256=receipt['answers_sha256'])
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x',encoding='utf-8') as f:json.dump(result,f,ensure_ascii=False,indent=2)
    print(json.dumps(result['translation']))

if __name__=='__main__':main()
