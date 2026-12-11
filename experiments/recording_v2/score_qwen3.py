"""Run in the established metrics environment after the training process exits."""
import json,subprocess,sys
import torch
from train_basic_translation import ROOT,read,save,sha,bleu
RUN=ROOT/'artifacts/qwen3_standardization_20261210/full';OUT=ROOT/'data/qwen3_test_20261210'
def main():
    OUT.mkdir(exist_ok=True);torch.set_num_threads(2)
    complete=json.loads((RUN/'complete.json').read_text('utf-8'));assert complete['test_predictions_complete']
    assert sha(RUN/'best/adapter_model.safetensors')==complete['adapter_sha256']
    from bleurt_pytorch import BleurtTokenizer,BleurtForSequenceClassification
    name='lucadiliello/BLEURT-20';revision='e22b9eb071dcb939da9fff08b20a7e746c72a830';cache=str(ROOT/'data/metric_models')
    tok=BleurtTokenizer.from_pretrained(name,revision=revision,cache_dir=cache,local_files_only=True)
    model=BleurtForSequenceClassification.from_pretrained(name,revision=revision,cache_dir=cache,local_files_only=True).cuda().eval()
    report={'selection':complete['selection'],'adapter_sha256':complete['adapter_sha256'],'bleurt_model':name,'bleurt_revision':revision,'splits':{}}
    for split in ['public','hidden']:
        base=ROOT/f'data/evaluation_joint_recording_v2_{split}/private';ap=base/'answers.jsonl';assert sha(ap)==json.loads((base/'receipt.json').read_text('utf-8'))['answers_sha256']
        answers=read(ap);predrows=read(RUN/f'{split}_predictions.jsonl');pred={r['sample_id']:r['standard_text'] for r in predrows}
        assert len(predrows)==len(pred)==len(answers) and set(pred)=={r['sample_id'] for r in answers}
        refs=[r['standard'] for r in answers];hyps=[pred[r['sample_id']] for r in answers];values=[]
        for i in range(0,len(refs),8):
            inputs=tok(refs[i:i+8],hyps[i:i+8],padding=True,truncation=False,return_tensors='pt');assert inputs['input_ids'].shape[1]<=512
            with torch.inference_mode():values.extend(model(**{k:v.cuda() for k,v in inputs.items()}).logits.flatten().cpu().tolist())
        result={'n':len(refs),'bleu':bleu(refs,hyps),'bleurt':sum(values)/len(values),'per_region':{},'hit_token_limit':sum(r['hit_token_limit'] for r in predrows),'predictions_sha256':sha(RUN/f'{split}_predictions.jsonl')}
        for region in sorted({r['label'] for r in answers}):
            ix=[i for i,r in enumerate(answers) if r['label']==region];result['per_region'][region]={'bleu':bleu([refs[i] for i in ix],[hyps[i] for i in ix]),'bleurt':sum(values[i] for i in ix)/len(ix)}
        report['splits'][split]={'qwen3_lora':result};save(OUT/'results.json',report);print('SCORED',split,result['bleu'],result['bleurt'],flush=True)
    save(OUT/'complete.json',{'results_sha256':sha(OUT/'results.json')})
    subprocess.run([sys.executable,str(ROOT/'scripts/reporting/update_site_qwen3.py')],check=True,cwd=ROOT)
    subprocess.run(['node','scripts/reporting/check_test_leaderboard.cjs',str(OUT/'combined_leaderboard.json')],check=True,cwd=ROOT)
    save(OUT/'site_complete.json',{'html_sha256':sha(ROOT/'site/dist/index.html'),'checks_passed':True})
if __name__=='__main__':main()
