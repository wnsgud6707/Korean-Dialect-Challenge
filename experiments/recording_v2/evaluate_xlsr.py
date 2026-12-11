"""Evaluate three frozen Validation-selected non-Whisper systems on both Tests."""
import json,gc,argparse
import torch
from xlsr_baselines import ROOT,OUT,Features,CTC,SpeechDecoder,infer,read,save,sha,bleu,edit
from xlsr_llm import AudioLLM
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--conformer',action='store_true');args=parser.parse_args()
    kinds=('ctc','direct') if args.conformer else ('ctc','direct','llm')
    prefix='conformer_' if args.conformer else ''
    result_prefix='conformer_' if args.conformer else 'xlsr_'
    torch.set_num_threads(2);torch.manual_seed(42);device='cuda'
    torch.cuda.set_per_process_memory_fraction(.85)
    out=ROOT/('data/conformer_tests_20261206' if args.conformer else 'data/xlsr_tests_20261206');out.mkdir(exist_ok=True)
    lock={k:{'checkpoint_sha256':sha(OUT/(prefix+k)/'best.pt'),'selection':json.loads((OUT/(prefix+k)/'selection.json').read_text('utf-8'))} for k in kinds}
    for k in lock:assert (OUT/(prefix+k)/'complete.json').exists()
    save(out/'selection_lock.json',lock)
    stores={s:Features(s+'_test') for s in ('public','hidden')}
    generated={}
    rules=json.loads((ROOT/'data/standardization_recording_v2/rules.json').read_text('utf-8'))
    for kind in kinds:
        folder=OUT/(prefix+kind)
        if kind=='llm':
            model=AudioLLM().to(device)
            state=torch.load(folder/'best.pt',map_location=device,weights_only=True)
            missing=model.load_state_dict(state,strict=False)
            assert not missing.unexpected_keys
            assert all(not (k.startswith('adapter.') or k.endswith('.a') or k.endswith('.b')) for k in missing.missing_keys)
        else:
            chars=json.loads((folder/'vocab.json').read_text('utf-8'))
            model=(CTC(len(chars)) if kind=='ctc' else SpeechDecoder(len(chars))).to(device)
            if args.conformer:
                from conformer_models import build
                model=build(kind,len(chars)).to(device)
            model.load_state_dict(torch.load(folder/'best.pt',map_location=device,weights_only=True))
        for split,store in stores.items():
            rows=[{'sample_id':sid} for sid in sorted(store.index)]
            text=model.infer(store,rows,device) if kind=='llm' else infer(model,store,rows,chars,device,kind)
            if kind=='ctc':text=[edit(t,rules,2,.8) for t in text]
            preds=[{'sample_id':r['sample_id'],'standard_text':t} for r,t in zip(rows,text)]
            p=out/f'{split}_{kind}_source_predictions.jsonl'
            p.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in preds),encoding='utf-8')
            generated[split,kind]={r['sample_id']:r['standard_text'] for r in preds}
            print('PREDICTED',split,kind,flush=True)
        del model;gc.collect();torch.cuda.empty_cache()
    from bleurt_pytorch import BleurtTokenizer,BleurtForSequenceClassification
    name='lucadiliello/BLEURT-20';revision='e22b9eb071dcb939da9fff08b20a7e746c72a830';cache=str(ROOT/'data/metric_models')
    tok=BleurtTokenizer.from_pretrained(name,revision=revision,cache_dir=cache,local_files_only=True)
    judge=BleurtForSequenceClassification.from_pretrained(name,revision=revision,cache_dir=cache,local_files_only=True).to(device).eval()
    report={'selection_lock':lock,'splits':{},'encoder_frozen':True,'bleurt_model':name,'bleurt_revision':revision}
    for split in stores:
        folder=ROOT/f'data/evaluation_joint_recording_v2_{split}';ap=folder/'private/answers.jsonl'
        assert sha(ap)==json.loads((folder/'private/receipt.json').read_text('utf-8'))['answers_sha256']
        answers=read(ap);answers.sort(key=lambda x:x['sample_id']);report['splits'][split]={}
        for kind in kinds:
            pred=generated[split,kind];assert set(pred)=={r['source_sample_id'] for r in answers}
            refs=[r['standard'] for r in answers];hyps=[pred[r['source_sample_id']] for r in answers];values=[]
            for i in range(0,len(refs),8):
                data=tok(refs[i:i+8],hyps[i:i+8],padding=True,truncation=False,return_tensors='pt');assert data['input_ids'].shape[1]<=512
                with torch.inference_mode():values.extend(judge(**{k:v.to(device) for k,v in data.items()}).logits.flatten().cpu().tolist())
            results={'n':len(refs),'bleu':bleu(refs,hyps),'bleurt':sum(values)/len(values),'per_region':{r:{'bleu':bleu([refs[j] for j,a in enumerate(answers) if a['label']==r],[hyps[j] for j,a in enumerate(answers) if a['label']==r]),'bleurt':sum(values[j] for j,a in enumerate(answers) if a['label']==r)/sum(a['label']==r for a in answers)} for r in sorted({a['label'] for a in answers})}}
            report['splits'][split][result_prefix+kind]=results;save(out/'results.json',report)
            print('SCORED',split,kind,results['bleu'],results['bleurt'],flush=True)
    assert all(sha(OUT/(prefix+k)/'best.pt')==lock[k]['checkpoint_sha256'] for k in lock)
    save(out/'complete.json',{'results_sha256':sha(out/'results.json'),'checkpoints_unchanged':True})
    import subprocess,sys
    subprocess.run([sys.executable,str(ROOT/('scripts/reporting/update_site_conformer.py' if args.conformer else 'scripts/reporting/update_site_xlsr.py'))],check=True,cwd=ROOT)
    subprocess.run(['node',str(ROOT/'scripts/reporting/check_test_leaderboard.cjs'),str(out/'combined_leaderboard.json')],check=True,cwd=ROOT)
    save(out/'site_complete.json',{'results_sha256':sha(out/'results.json'),'html_sha256':sha(ROOT/'site/dist/index.html'),'leaderboard_checks_passed':True})
    print('DONE ALL XLSR TESTS',flush=True)
if __name__=='__main__':main()
