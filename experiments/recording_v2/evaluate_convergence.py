"""Evaluate locked continuation selections. No training or model selection."""
import argparse,json,gc,sys
import torch
from train_convergence import Task,REGISTRY,OUT,ROOT,atomic_json,sha,read,bleu
RESULT=ROOT/'data/convergence_test_20261210'

def generate(key):
    folder=OUT/key;receipt=json.loads((folder/'complete.json').read_text('utf-8'))
    assert receipt['reason']!='smoke_only'
    digest=sha(folder/'best.pt');assert digest==receipt['best_sha256']
    dest=RESULT/key;dest.mkdir(parents=True,exist_ok=True)
    lock={'model':key,'checkpoint_sha256':digest,'training':receipt}
    if (dest/'lock.json').exists():assert json.loads((dest/'lock.json').read_text('utf-8'))==lock
    atomic_json(dest/'lock.json',lock)
    if (dest/'predictions_complete.json').exists():return
    task=Task(key,folder);task.restore(torch.load(folder/'best.pt',map_location='cpu',weights_only=True));task.model.eval()
    for split in ('public','hidden'):
        path=dest/f'{split}.json'
        if path.exists():continue
        base=ROOT/f'data/evaluation_joint_recording_v2_{split}/private'
        assert sha(base/'answers.jsonl')==json.loads((base/'receipt.json').read_text('utf-8'))['answers_sha256']
        answers=read(base/'answers.jsonl')
        if key=='classification':
            b=task.b;rows,_=b.load_split(ROOT/'data/benchmark_recording_v2',split+'_test')
            extractor=b.AutoFeatureExtractor.from_pretrained(task.source,local_files_only=True)
            encoder=b.Wav2Vec2BertForSequenceClassification.from_pretrained(task.source,local_files_only=True).cuda().eval()
            predicted={}
            with torch.inference_mode():
                for i in range(0,len(rows),2):
                    batch=rows[i:i+2];features=b.pooled_encoder(encoder,b.batch_inputs(batch,extractor,'cuda'))
                    ids=task.model(features).argmax(-1).cpu().tolist()
                    predicted.update({r['sample_id']:b.LABELS[n] for r,n in zip(batch,ids)})
            del encoder;gc.collect();torch.cuda.empty_cache()
            hyps=[predicted[r['source_sample_id']] for r in answers]
            metric=b.classification_metrics([b.LABELS.index(r['label']) for r in answers],[b.LABELS.index(t) for t in hyps])
            atomic_json(dest/f'{split}_metrics.json',metric)
        else:
            cache={r['sample_id']:r['transcript'] for r in read(ROOT/f'data/basic_translation_test_20261203/{split}_asr.jsonl')}
            assert set(cache)=={r['sample_id'] for r in answers}
            rows=[{'sample_id':r['source_sample_id'],'transcript':cache[r['sample_id']]} for r in answers]
            if task.family=='text':
                from train_basic_translation import predict
                hyps=predict(task.model,[r['transcript'] for r in rows],task.vocab,task.chars,'cuda',32)
            elif task.family=='xlsr':
                from xlsr_baselines import Features,infer,edit
                hyps=infer(task.model,Features(split+'_test'),rows,task.chars,'cuda',task.kind)
                if task.kind=='ctc':
                    rules=json.loads((ROOT/'data/standardization_recording_v2/rules.json').read_text('utf-8'));hyps=[edit(t,rules,2,.8) for t in hyps]
            elif task.family=='trends':
                from translation_trends import Store,infer
                hyps=infer(task.model,Store(split+'_test','mel' if task.kind=='mel_conformer' else 'whisper'),rows,task.chars,'cuda')
            elif task.family=='llm':
                from xlsr_baselines import Features
                hyps=task.model.infer(Features(split+'_test'),rows,'cuda')
            else:hyps=task.q.predict(task.tokenizer,task.model,rows,dest/f'{split}_generation.jsonl')
        atomic_json(path,[{'sample_id':r['sample_id'],'source_sample_id':r['source_sample_id'],'prediction':t} for r,t in zip(answers,hyps)])
    assert sha(folder/'best.pt')==digest
    atomic_json(dest/'predictions_complete.json',{'checkpoint_sha256':digest,'files':{s:sha(dest/f'{s}.json') for s in ('public','hidden')}})

def score(key):
    dest=RESULT/key;receipt=json.loads((dest/'predictions_complete.json').read_text('utf-8'))
    if (dest/'results.json').exists():return
    from bleurt_pytorch import BleurtTokenizer,BleurtForSequenceClassification
    name='lucadiliello/BLEURT-20';revision='e22b9eb071dcb939da9fff08b20a7e746c72a830';cache=str(ROOT/'data/metric_models')
    if key!='classification':
        tok=BleurtTokenizer.from_pretrained(name,revision=revision,cache_dir=cache,local_files_only=True)
        judge=BleurtForSequenceClassification.from_pretrained(name,revision=revision,cache_dir=cache,local_files_only=True).cuda().eval()
    result={'lock':json.loads((dest/'lock.json').read_text('utf-8')),'splits':{}}
    for split in ('public','hidden'):
        assert sha(dest/f'{split}.json')==receipt['files'][split]
        if key=='classification':
            result['splits'][split]=json.loads((dest/f'{split}_metrics.json').read_text('utf-8'));continue
        base=ROOT/f'data/evaluation_joint_recording_v2_{split}/private'
        assert sha(base/'answers.jsonl')==json.loads((base/'receipt.json').read_text('utf-8'))['answers_sha256']
        rows=read(base/'answers.jsonl');pred=json.loads((dest/f'{split}.json').read_text('utf-8'))
        assert [r['sample_id'] for r in rows]==[r['sample_id'] for r in pred]
        refs=[r['standard'] for r in rows];hyps=[r['prediction'] for r in pred];values=[]
        for i in range(0,len(rows),8):
            batch=tok(refs[i:i+8],hyps[i:i+8],padding=True,truncation=False,return_tensors='pt');assert batch['input_ids'].shape[1]<=512
            with torch.inference_mode():values.extend(judge(**{k:v.cuda() for k,v in batch.items()}).logits.flatten().cpu().tolist())
        metric={'n':len(rows),'bleu':bleu(refs,hyps),'bleurt':sum(values)/len(values),'per_region':{}}
        for region in sorted({r['label'] for r in rows}):
            ix=[i for i,r in enumerate(rows) if r['label']==region]
            metric['per_region'][region]={'bleu':bleu([refs[i] for i in ix],[hyps[i] for i in ix]),'bleurt':sum(values[i] for i in ix)/len(ix)}
        result['splits'][split]=metric
    atomic_json(dest/'results.json',result)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--model',choices=list(REGISTRY),required=True);p.add_argument('--score',action='store_true');a=p.parse_args()
    torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.9)
    (score if a.score else generate)(a.model)
