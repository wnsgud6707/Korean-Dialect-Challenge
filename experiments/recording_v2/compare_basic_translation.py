"""Compare the frozen basic checkpoints on Validation, never Test."""
import json
import sys
import time
from pathlib import Path
import torch
from train_basic_translation import ROOT, read, save, sha, bleu
sys.path.insert(0,str(ROOT/'experiments/standardization_v1'))
from improve import edit

def main():
    torch.set_num_threads(2)
    base=ROOT/'artifacts/basic_translation_20261202'
    rows=read(ROOT/'data/expansion_v2/selection/validation.jsonl')
    refs={r['sample_id']:r['standard'] for r in rows}; ids=sorted(refs)
    asr=read(ROOT/'data/standardization_recording_v2/asr_turbo_validation.jsonl')
    hypotheses={'whisper_turbo_only':{r['sample_id']:r['transcript'] for r in asr},
                'whisper_turbo_phrase_rules':{r['sample_id']:r['standard_candidate'] for r in asr}}
    runs={'gru':'gru','transformer':'transformer_uniform'}
    for kind,directory in runs.items():
        run=base/directory
        assert (run/'final_validation.json').exists(), 'Training not finished'
        hypotheses[kind]={r['sample_id']:r['standard_text'] for r in read(run/'validation_predictions.jsonl')}
    assert all(set(h)==set(refs) for h in hypotheses.values())
    report=dict(split='validation',n=len(ids),test_used=False,selection='Checkpoints chosen by Validation speech-input BLEU',
                baseline_preserved=True,bleu_settings='NFC + punctuation to spaces; whitespace eojeol; sacrebleu 2.6.0; BLEU-4; smooth exp; effective_order false',models={})
    for kind,h in hypotheses.items():
        item=dict(speech_bleu=bleu([refs[i] for i in ids],[h[i] for i in ids]))
        if kind in runs:
            run=base/runs[kind]
            item.update(json.loads((run/'final_validation.json').read_text('utf-8')))
            item['best_epoch']=json.loads((run/'selection.json').read_text('utf-8'))['epoch']
            item['config']=json.loads((run/'config.json').read_text('utf-8'))
            item['checkpoint_sha256']=sha(run/'best.pt')
        report['models'][kind]=item
    # Reference-only semantic metric; do not present it as S-Faithful or accuracy.
    from bleurt_pytorch import BleurtTokenizer,BleurtForSequenceClassification
    cache=str(ROOT/'data/metric_models')
    name='lucadiliello/BLEURT-20';revision='e22b9eb071dcb939da9fff08b20a7e746c72a830'
    tokenizer=BleurtTokenizer.from_pretrained(name,revision=revision,cache_dir=cache,local_files_only=True)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    if device=='cuda':torch.cuda.set_per_process_memory_fraction(.40)
    model=BleurtForSequenceClassification.from_pretrained(name,revision=revision,cache_dir=cache,local_files_only=True).to(device).eval()
    for kind,h in hypotheses.items():
        values=[]
        for start in range(0,len(ids),4):
            batch=ids[start:start+4]
            inputs=tokenizer([refs[i] for i in batch],[h[i] for i in batch],padding=True,truncation=False,return_tensors='pt')
            assert inputs['input_ids'].shape[1]<=512
            with torch.inference_mode():values.extend(model(**{k:v.to(device) for k,v in inputs.items()}).logits.flatten().cpu().tolist())
            if start%800==0:print(kind,start,len(ids),flush=True)
        report['models'][kind]['bleurt_mean']=sum(values)/len(values)
        save(base/'validation_comparison.json',report)
        print(kind,report['models'][kind]['speech_bleu'],report['models'][kind]['bleurt_mean'],flush=True)
    report['semantic_metric']=dict(model=name,revision=revision,implementation='PyTorch port',normalization='raw strings',limitation='Reference similarity only, not accuracy or human-validated faithfulness')
    save(base/'validation_comparison.json',report)
    print('DONE comparison',flush=True)

if __name__=='__main__':main()
