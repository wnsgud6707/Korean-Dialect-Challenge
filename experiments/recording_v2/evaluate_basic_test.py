"""Frozen-checkpoint Test evaluation; all pipelines share identical ASR output."""
import os
os.environ['OMP_NUM_THREADS']='2'
os.environ['TOKENIZERS_PARALLELISM']='false'
import json,sys,wave,time,gc
from pathlib import Path
import numpy as np
import torch
from train_basic_translation import ROOT,Translator,read,save,sha,predict,bleu
from improve import edit

OUT=ROOT/'data/basic_translation_test_20261203'
RUNS={'gru':'gru','transformer':'transformer_uniform'}
MODELS=['asr_only','phrase_rules','gru','transformer']
def load_json(p):return json.loads(p.read_text('utf-8'))
def main():
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(2);torch.manual_seed(42)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    if device=='cuda':torch.cuda.set_per_process_memory_fraction(.55)
    paths={k:ROOT/'artifacts/basic_translation_20261202'/v for k,v in RUNS.items()}
    lock={'checkpoints':{k:sha(v/'best.pt') for k,v in paths.items()},'selection':'Previously selected Validation checkpoints; no Test-based tuning',
          'asr_revision':load_json(ROOT/'data/standardization_models/asr_turbo/receipt.json')['revision'],
          'asr_weights_sha256':sha(ROOT/'data/standardization_models/asr_turbo/model.safetensors'),
          'asr_batch':4,'language':'ko','task':'transcribe','max_new_tokens':160,'do_sample':False,'seed':42,
          'rules_sha256':sha(ROOT/'data/standardization_recording_v2/rules.json'),
          'inputs':{s:sha(ROOT/f'data/evaluation_joint_recording_v2_{s}/inputs/inputs.jsonl') for s in ('public','hidden')}}
    if (OUT/'lock.json').exists():assert load_json(OUT/'lock.json')==lock
    else:save(OUT/'lock.json',lock)
    from transformers import WhisperProcessor,WhisperForConditionalGeneration
    model_path=ROOT/'data/standardization_models/asr_turbo'
    processor=WhisperProcessor.from_pretrained(model_path,local_files_only=True)
    dtype=torch.float16 if device=='cuda' else torch.float32
    model=WhisperForConditionalGeneration.from_pretrained(model_path,local_files_only=True,torch_dtype=dtype).to(device).eval()
    model.config.forced_decoder_ids=None;model.generation_config.forced_decoder_ids=None
    for split in ('public','hidden'):
        base=ROOT/f'data/evaluation_joint_recording_v2_{split}/inputs'
        inputs=read(base/'inputs.jsonl');cache=OUT/f'{split}_asr.jsonl'
        done={r['sample_id']:r for r in read(cache)} if cache.exists() else {}
        assert len({r['sample_id'] for r in inputs})==len(inputs)
        assert set(done).issubset({r['sample_id'] for r in inputs})
        todo=[r for r in inputs if r['sample_id'] not in done]
        with cache.open('a',encoding='utf-8') as f:
            for start in range(0,len(todo),4):
                batch=todo[start:start+4];arrays=[]
                for r in batch:
                    p=(base/r['path']).resolve();assert p.is_relative_to(base.resolve())
                    with wave.open(str(p),'rb') as w:
                        assert (w.getframerate(),w.getnchannels(),w.getsampwidth())==(16000,1,2)
                        arrays.append(np.frombuffer(w.readframes(w.getnframes()),dtype='<i2').astype(np.float32)/32768)
                features=processor(arrays,sampling_rate=16000,return_tensors='pt',return_attention_mask=True)
                with torch.inference_mode():ids=model.generate(features.input_features.to(device,dtype=dtype),attention_mask=features.attention_mask.to(device),language='ko',task='transcribe',max_new_tokens=160,do_sample=False)
                texts=processor.batch_decode(ids,skip_special_tokens=True)
                for r,t in zip(batch,texts):f.write(json.dumps({'sample_id':r['sample_id'],'transcript':t.strip()},ensure_ascii=False)+'\n')
                f.flush()
                if start%200==0:print('ASR',split,len(done)+start+len(batch),len(inputs),flush=True)
    del model,processor;gc.collect()
    if device=='cuda':torch.cuda.empty_cache()
    rules=load_json(ROOT/'data/standardization_recording_v2/rules.json')
    chosen=load_json(ROOT/'data/standardization_recording_v2/text_evaluation.json')['selected']
    for split in ('public','hidden'):
        rows=read(OUT/f'{split}_asr.jsonl');rows.sort(key=lambda r:r['sample_id'])
        outputs={k:[r['transcript'] for r in rows] for k in ('asr_only',)}
        outputs['phrase_rules']=[edit(r['transcript'],rules,chosen['support'],chosen['confidence']) for r in rows]
        for kind,run in paths.items():
            assert sha(run/'best.pt')==lock['checkpoints'][kind]
            chars=load_json(run/'vocab.json');vocab={c:i for i,c in enumerate(chars)}
            net=Translator(len(chars),kind).to(device).eval()
            net.load_state_dict(torch.load(run/'best.pt',map_location=device,weights_only=True))
            outputs[kind]=predict(net,[r['transcript'] for r in rows],vocab,chars,device)
            del net
        for kind,texts in outputs.items():
            (OUT/f'{split}_{kind}_predictions.jsonl').write_text(''.join(json.dumps({'sample_id':r['sample_id'],'standard_text':t},ensure_ascii=False)+'\n' for r,t in zip(rows,texts)),encoding='utf-8')
        print('GENERATED',split,flush=True)
    if device=='cuda':torch.cuda.empty_cache()
    # References are opened only after generation is complete.
    from bleurt_pytorch import BleurtTokenizer,BleurtForSequenceClassification
    name='lucadiliello/BLEURT-20';revision='e22b9eb071dcb939da9fff08b20a7e746c72a830'
    cache=str(ROOT/'data/metric_models')
    tok=BleurtTokenizer.from_pretrained(name,revision=revision,cache_dir=cache,local_files_only=True)
    scorer=BleurtForSequenceClassification.from_pretrained(name,revision=revision,cache_dir=cache,local_files_only=True).to(device).eval()
    report={'date':'2026-12-03','lock':lock,'bleurt':{'model':name,'revision':revision,'implementation':'PyTorch port, reference-based similarity, not accuracy'},'bleu':'sacrebleu 2.6.0 corpus BLEU4; NFC/alphanumeric-space normalization; tok none; smooth exp; effective_order false','splits':{}}
    for split in ('public','hidden'):
        base=ROOT/f'data/evaluation_joint_recording_v2_{split}'
        ap=base/'private/answers.jsonl';assert sha(ap)==load_json(base/'private/receipt.json')['answers_sha256']
        answers=read(ap);answers.sort(key=lambda r:r['sample_id']);ids=[r['sample_id'] for r in answers]
        original={r['sample_id']:r['standard_text'] for r in read(base/'baseline_predictions.jsonl')}
        results={}
        for kind in MODELS:
            pp=OUT/f'{split}_{kind}_predictions.jsonl'
            pr=read(pp);preds={r['sample_id']:r['standard_text'] for r in pr}
            assert len(preds)==len(pr)==len(ids) and set(preds)==set(ids)
            refs=[r['standard'] for r in answers];hyps=[preds[i] for i in ids]
            scores=[]
            for start in range(0,len(ids),4):
                features=tok(refs[start:start+4],hyps[start:start+4],padding=True,truncation=False,return_tensors='pt')
                assert features['input_ids'].shape[1]<=512
                with torch.inference_mode():scores.extend(scorer(**{k:v.to(device) for k,v in features.items()}).logits.flatten().cpu().tolist())
            results[kind]={'n':len(ids),'bleu':bleu(refs,hyps),'bleurt':sum(scores)/len(scores),'predictions_sha256':sha(pp),
                           'per_region':{r:{'bleu':bleu([refs[j] for j,a in enumerate(answers) if a['label']==r],[hyps[j] for j,a in enumerate(answers) if a['label']==r]),'bleurt':sum(scores[j] for j,a in enumerate(answers) if a['label']==r)/sum(a['label']==r for a in answers)} for r in sorted({a['label'] for a in answers})}}
            if kind=='phrase_rules':results[kind]['changed_vs_old_batch1']=sum(preds[i]!=original[i] for i in ids)
            print('SCORED',split,kind,results[kind]['bleu'],results[kind]['bleurt'],flush=True)
            report['splits'][split]=results;save(OUT/'results.json',report)
    save(OUT/'complete.json',{'results_sha256':sha(OUT/'results.json'),'checkpoints_unchanged':all(sha(p/'best.pt')==lock['checkpoints'][k] for k,p in paths.items())})
    print('DONE ALL TEST EVALUATION',flush=True)
if __name__=='__main__':main()
