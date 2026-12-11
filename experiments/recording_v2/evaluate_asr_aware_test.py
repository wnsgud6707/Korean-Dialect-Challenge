"""Evaluate the Validation-selected ASR-aware checkpoint on fixed cached Test ASR."""
import json,gc,argparse
import torch
from train_basic_translation import ROOT,Translator,read,save,sha,predict,bleu
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',type=__import__('pathlib').Path,default=ROOT/'artifacts/basic_translation_20261202/transformer_asr_aware_20261204')
    parser.add_argument('--output',type=__import__('pathlib').Path,default=ROOT/'data/asr_aware_test_20261205')
    parser.add_argument('--copy',action='store_true')
    parser.add_argument('--name',default='Whisper turbo + ASR-aware Transformer')
    args=parser.parse_args()
    torch.set_num_threads(2);torch.manual_seed(42)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    if device=='cuda':torch.cuda.set_per_process_memory_fraction(.8)
    run=args.run
    base=ROOT/'data/basic_translation_test_20261203'
    out=args.output;out.mkdir(exist_ok=True)
    assert (run/'selection.json').exists()
    vp=run/'vocab.json' if (run/'vocab.json').exists() else run.parent/'vocab.json'
    chars=json.loads(vp.read_text('utf-8'));vocab={c:i for i,c in enumerate(chars)}
    lock={'checkpoint_sha256':sha(run/'best.pt'),'selection':json.loads((run/'selection.json').read_text('utf-8')),'test_asr_sha256':{s:sha(base/f'{s}_asr.jsonl') for s in ('public','hidden')}}
    save(out/'lock.json',lock)
    if args.copy:
        from train_copy_translation import CopyTranslator
        net=CopyTranslator(len(chars)).to(device).eval()
    else:net=Translator(len(chars),'transformer').to(device).eval()
    net.load_state_dict(torch.load(run/'best.pt',map_location=device,weights_only=True))
    for split in ('public','hidden'):
        rows=read(base/f'{split}_asr.jsonl');rows.sort(key=lambda x:x['sample_id'])
        outputs=predict(net,[r['transcript'] for r in rows],vocab,chars,device,batch_size=64)
        (out/f'{split}_predictions.jsonl').write_text(''.join(json.dumps({'sample_id':r['sample_id'],'standard_text':t},ensure_ascii=False)+'\n' for r,t in zip(rows,outputs)),encoding='utf-8')
        print('GENERATED',split,flush=True)
    del net;gc.collect()
    if device=='cuda':torch.cuda.empty_cache()
    from bleurt_pytorch import BleurtTokenizer,BleurtForSequenceClassification
    name='lucadiliello/BLEURT-20';revision='e22b9eb071dcb939da9fff08b20a7e746c72a830'
    cache=str(ROOT/'data/metric_models')
    tok=BleurtTokenizer.from_pretrained(name,revision=revision,cache_dir=cache,local_files_only=True)
    model=BleurtForSequenceClassification.from_pretrained(name,revision=revision,cache_dir=cache,local_files_only=True).to(device).eval()
    report={'model':args.name,'copy_head':args.copy,'lock':lock,'splits':{},'bleurt_model':name,'bleurt_revision':revision}
    for split in ('public','hidden'):
        evaldir=ROOT/f'data/evaluation_joint_recording_v2_{split}'
        ap=evaldir/'private/answers.jsonl'
        assert sha(ap)==json.loads((evaldir/'private/receipt.json').read_text('utf-8'))['answers_sha256']
        answers=read(ap);answers.sort(key=lambda x:x['sample_id'])
        pp=out/f'{split}_predictions.jsonl';pr=read(pp);preds={r['sample_id']:r['standard_text'] for r in pr}
        assert len(preds)==len(pr)==len(answers) and set(preds)=={r['sample_id'] for r in answers}
        refs=[r['standard'] for r in answers];hyps=[preds[r['sample_id']] for r in answers];values=[]
        for start in range(0,len(refs),8):
            x=tok(refs[start:start+8],hyps[start:start+8],padding=True,truncation=False,return_tensors='pt')
            assert x['input_ids'].shape[1]<=512
            with torch.inference_mode():values.extend(model(**{k:v.to(device) for k,v in x.items()}).logits.flatten().cpu().tolist())
        report['splits'][split]={'n':len(refs),'bleu':bleu(refs,hyps),'bleurt':sum(values)/len(values),'predictions_sha256':sha(pp),'per_region':{r:{'bleu':bleu([refs[j] for j,a in enumerate(answers) if a['label']==r],[hyps[j] for j,a in enumerate(answers) if a['label']==r]),'bleurt':sum(values[j] for j,a in enumerate(answers) if a['label']==r)/sum(a['label']==r for a in answers)} for r in sorted({a['label'] for a in answers})}}
        save(out/'results.json',report);print(split,report['splits'][split]['bleu'],report['splits'][split]['bleurt'],flush=True)
    assert sha(run/'best.pt')==lock['checkpoint_sha256']
    save(out/'complete.json',{'results_sha256':sha(out/'results.json'),'checkpoint_unchanged':True})
    print('DONE',flush=True)
if __name__=='__main__':main()
