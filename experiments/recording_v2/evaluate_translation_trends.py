"""Frozen selections, identical Test sets and BLEU/BLEURT definitions."""
import json,gc,subprocess,sys
import torch
from translation_trends import ROOT,OUT,KINDS,Model,Store,infer,read,save,sha,bleu
RESULT=ROOT/'data/translation_trends_test_20261209'
def main():
    torch.set_num_threads(2);torch.manual_seed(42);torch.cuda.set_per_process_memory_fraction(.8)
    RESULT.mkdir(exist_ok=True)
    lock={k:{'sha256':sha(OUT/k/'best.pt'),'selection':json.loads((OUT/k/'selection.json').read_text('utf-8'))} for k in KINDS}
    for k in KINDS:assert (OUT/k/'complete.json').exists()
    save(RESULT/'selection_lock.json',lock)
    answers={};asr={}
    for split in ['public','hidden']:
        base=ROOT/f'data/evaluation_joint_recording_v2_{split}/private';p=base/'answers.jsonl'
        assert sha(p)==json.loads((base/'receipt.json').read_text('utf-8'))['answers_sha256']
        answers[split]=read(p)
        cache={r['sample_id']:r['transcript'] for r in read(ROOT/f'data/basic_translation_test_20261203/{split}_asr.jsonl')}
        assert set(cache)=={r['sample_id'] for r in answers[split]}
        asr[split]={r['source_sample_id']:cache[r['sample_id']] for r in answers[split]}
    generated={}
    for kind in KINDS:
        folder=OUT/kind;chars=json.loads((folder/'vocab.json').read_text('utf-8'));model=Model(len(chars),kind).cuda()
        model.load_state_dict(torch.load(folder/'best.pt',map_location='cuda',weights_only=True))
        for split in answers:
            store=Store(split+'_test','mel' if kind=='mel_conformer' else 'whisper')
            rows=[{'sample_id':sid,'transcript':asr[split][sid]} for sid in sorted(store.index)]
            texts=infer(model,store,rows,chars,'cuda');generated[split,kind]={r['sample_id']:t for r,t in zip(rows,texts)}
            (RESULT/f'{split}_{kind}.jsonl').write_text(''.join(json.dumps({'sample_id':r['sample_id'],'standard_text':t},ensure_ascii=False)+'\n' for r,t in zip(rows,texts)),encoding='utf-8')
            print('PREDICTED',kind,split,flush=True)
        del model;gc.collect();torch.cuda.empty_cache()
    from bleurt_pytorch import BleurtTokenizer,BleurtForSequenceClassification
    name='lucadiliello/BLEURT-20';revision='e22b9eb071dcb939da9fff08b20a7e746c72a830';cache=str(ROOT/'data/metric_models')
    tok=BleurtTokenizer.from_pretrained(name,revision=revision,cache_dir=cache,local_files_only=True)
    judge=BleurtForSequenceClassification.from_pretrained(name,revision=revision,cache_dir=cache,local_files_only=True).cuda().eval()
    report={'selection_lock':lock,'splits':{},'bleurt_model':name,'bleurt_revision':revision,'test_used_for_selection':False}
    for split,rows in answers.items():
        report['splits'][split]={}
        for kind in KINDS:
            predictions=generated[split,kind];assert set(predictions)=={r['source_sample_id'] for r in rows}
            refs=[r['standard'] for r in rows];hyps=[predictions[r['source_sample_id']] for r in rows];values=[]
            for i in range(0,len(rows),8):
                data=tok(refs[i:i+8],hyps[i:i+8],padding=True,truncation=False,return_tensors='pt');assert data['input_ids'].shape[1]<=512
                with torch.inference_mode():values.extend(judge(**{k:v.cuda() for k,v in data.items()}).logits.flatten().cpu().tolist())
            r={'n':len(rows),'bleu':bleu(refs,hyps),'bleurt':sum(values)/len(values),'per_region':{}}
            for region in sorted({x['label'] for x in rows}):
                ix=[i for i,x in enumerate(rows) if x['label']==region]
                r['per_region'][region]={'bleu':bleu([refs[i] for i in ix],[hyps[i] for i in ix]),'bleurt':sum(values[i] for i in ix)/len(ix)}
            report['splits'][split]['trends_'+kind]=r;save(RESULT/'results.json',report);print('SCORED',split,kind,r['bleu'],r['bleurt'],flush=True)
    assert all(sha(OUT/k/'best.pt')==lock[k]['sha256'] for k in KINDS)
    save(RESULT/'complete.json',{'results_sha256':sha(RESULT/'results.json'),'checkpoints_unchanged':True})
    subprocess.run([sys.executable,str(ROOT/'scripts/reporting/update_site_translation_trends.py')],check=True,cwd=ROOT)
    subprocess.run(['node','scripts/reporting/check_test_leaderboard.cjs',str(RESULT/'combined_leaderboard.json')],check=True,cwd=ROOT)
    save(RESULT/'site_complete.json',{'html_sha256':sha(ROOT/'site/dist/index.html'),'checks_passed':True})
if __name__=='__main__':main()
