"""Validation-stopped continuation of every trainable leaderboard model.

Old artifacts are immutable. Start from their selected weights with a fresh
optimizer; this is continuation, not an exact resumption of the original run.
This module never reads Test examples or Test scores.
"""
import argparse, json, math, os, random, sys, time
from pathlib import Path
import torch
from torch import nn
from train_basic_translation import ROOT, Translator, read, sha, bleu, tensor_batch, predict, encode, PAD
from xlsr_baselines import examples

OUT = ROOT/'artifacts/convergence_20261210'
REGISTRY = {
 'classification': ('classification','artifacts/baseline_freeze_v2/best'),
 'gru': ('text','artifacts/basic_translation_20261202/gru'),
 'transformer': ('text','artifacts/basic_translation_20261202/transformer_uniform'),
 'asr_aware_transformer': ('text','artifacts/basic_translation_20261202/transformer_asr_aware_20261204'),
 'continued_transformer': ('text','artifacts/copy_translation_20261206/continued'),
 'copy_transformer': ('text','artifacts/copy_translation_20261206/copy'),
 'xlsr_ctc': ('xlsr','artifacts/xlsr_baselines_20261206/ctc'),
 'xlsr_direct': ('xlsr','artifacts/xlsr_baselines_20261206/direct'),
 'conformer_ctc': ('xlsr','artifacts/xlsr_baselines_20261206/conformer_ctc'),
 'conformer_direct': ('xlsr','artifacts/xlsr_baselines_20261206/conformer_direct'),
 **{'trends_'+k:('trends','artifacts/translation_trends_20261209/'+k) for k in ['mel_conformer','whisper_conformer','joint_asr_st','audio_text']},
 'qwen3_lora': ('qwen','artifacts/qwen3_standardization_20261210/full'),
 'xlsr_llm': ('llm','artifacts/xlsr_baselines_20261206/llm'),
}

def atomic_json(path, value):
    path=Path(path);temp=path.with_suffix(path.suffix+'.tmp')
    with temp.open('w',encoding='utf-8') as f:
        json.dump(value,f,ensure_ascii=False,indent=2);f.flush();os.fsync(f.fileno())
    os.replace(temp,path)

def atomic_pt(path, value):
    temp=path.with_suffix('.tmp')
    with temp.open('wb') as f:torch.save(value,f);f.flush();os.fsync(f.fileno())
    os.replace(temp,path)

def ctcloss(logits,lengths,rows,vocab):
    targets=[torch.tensor(encode(r['dialect'],vocab)[1:-1],device='cuda',dtype=torch.long) for r in rows]
    assert all(int(n)>=len(t)+int((t[1:]==t[:-1]).sum()) for n,t in zip(lengths,targets))
    return nn.functional.ctc_loss(logits.log_softmax(-1).transpose(0,1),torch.cat(targets),lengths,torch.tensor([len(t) for t in targets],device='cuda'),blank=PAD,zero_infinity=False)

class Task:
    def __init__(self,key,folder):
        self.key=key;self.family,source=REGISTRY[key];self.source=ROOT/source;self.folder=folder
        self.batch=16;self.accumulation=1;self.lr=1e-4;self.delta=.05;self.max_epochs=100
        self.hashes={};self.stores={}
        if self.family=='classification':
            sys.path.insert(0,str(ROOT/'scripts'))
            import baseline as b
            b.dependencies();self.b=b
            pairs={s:b.load_split(ROOT/'data/benchmark_recording_v2',s) for s in ('train','validation')}
            self.train,self.val=pairs['train'][0],pairs['validation'][0]
            self.hashes={s:x[1] for s,x in pairs.items()}
            cache=torch.load(ROOT/'artifacts/baseline_freeze_v2/frozen_features.pt',map_location='cpu',weights_only=False)
            assert cache['manifest_hashes']==self.hashes
            self.features={'train':cache['train'],'validation':cache['validation']}
            original=b.Wav2Vec2BertForSequenceClassification.from_pretrained(self.source,local_files_only=True)
            self.model=nn.Sequential(original.projector,original.classifier).cuda();del original
            self.batch=32;self.lr=5e-5;self.delta=.0005;self.max_epochs=200
            self.source_file=self.source/'model.safetensors'
            return
        self.train,self.val=examples('train'),examples('validation')
        self.hashes={s:sha(ROOT/f'data/expansion_v2/selection/{s}.jsonl') for s in ('train','validation')}
        assert not {(r['datasetkey'],r['recording_id']) for r in self.train}&{(r['datasetkey'],r['recording_id']) for r in self.val}
        if self.family in ('text','qwen') or key=='trends_audio_text':
            from translation_trends import transcripts
            for split,rows in [('train',self.train),('validation',self.val)]:
                ts,digest=transcripts(split);assert set(ts)=={r['sample_id'] for r in rows}
                self.hashes[split+'_asr']=digest
                for r in rows:r['transcript']=ts[r['sample_id']]
        if self.family in ('text','xlsr','trends'):
            vp=self.source/'vocab.json'
            if not vp.exists():vp=self.source.parent/'vocab.json'
            self.chars=json.loads(vp.read_text('utf-8'));self.vocab={c:i for i,c in enumerate(self.chars)}
            atomic_json(folder/'vocab.json',self.chars)
        if self.family=='text':
            from train_copy_translation import CopyTranslator
            self.model=CopyTranslator(len(self.chars)) if key=='copy_transformer' else Translator(len(self.chars),'gru' if key=='gru' else 'transformer')
            self.batch=32;self.lr=.0003 if key=='gru' else .00005
        elif self.family=='xlsr':
            from xlsr_baselines import CTC,SpeechDecoder,Features
            from conformer_models import build
            self.kind='ctc' if key.endswith('ctc') else 'direct'
            self.model=build(self.kind,len(self.chars)) if key.startswith('conformer') else (CTC(len(self.chars)) if self.kind=='ctc' else SpeechDecoder(len(self.chars)))
            self.stores={s:Features(s) for s in ('train','validation')}
        elif self.family=='trends':
            from translation_trends import Model,Store
            self.kind=key.removeprefix('trends_');self.model=Model(len(self.chars),self.kind)
            self.stores={s:Store(s,'mel' if self.kind=='mel_conformer' else 'whisper') for s in ('train','validation')}
        elif self.family=='llm':
            from xlsr_llm import AudioLLM,Features
            self.model=AudioLLM();self.stores={s:Features(s) for s in ('train','validation')}
            self.batch=2;self.accumulation=8;self.lr=5e-5;self.max_epochs=30
        elif self.family=='qwen':
            import qwen3_standardization as q
            self.q=q;self.tokenizer,self.model=q.load();self.batch=2;self.accumulation=8;self.lr=5e-5;self.max_epochs=30
            from safetensors.torch import load_file
            self.source_file=self.source/'best/adapter_model.safetensors'
            self.restore(load_file(str(self.source_file)))
            return
        self.source_file=self.source/'best.pt'
        weights=torch.load(self.source_file,map_location='cpu',weights_only=True)
        self.restore(weights);self.model.cuda()
        for split,store in self.stores.items():assert set(store.index)=={r['sample_id'] for r in (self.train if split=='train' else self.val)}

    def weights(self):
        if self.family=='qwen':state=self.q.get_peft_model_state_dict(self.model)
        elif self.family=='llm':state=self.model.weights()
        else:state=self.model.state_dict()
        return {k:v.detach().cpu().clone() for k,v in state.items()}

    def restore(self,state):
        if self.family=='qwen':
            result=self.q.set_peft_model_state_dict(self.model,state)
            assert not result.unexpected_keys and not any('lora_' in k for k in result.missing_keys)
        elif self.family=='llm':
            result=self.model.load_state_dict(state,strict=False)
            assert not result.unexpected_keys and not any(k.startswith('adapter.') or k.endswith(('.a','.b')) for k in result.missing_keys)
        else:self.model.load_state_dict(state)

    def mode_train(self):
        self.model.train()
        lm=self.model if self.family=='qwen' else self.model.lm if self.family=='llm' else None
        if lm is not None:
            lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False});lm.config.use_cache=False

    def loss(self,rows):
        if self.family=='classification':
            x=torch.stack([self.features['train'][r['sample_id']] for r in rows]).cuda()
            return nn.functional.cross_entropy(self.model(x),torch.tensor([self.b.LABELS.index(r['region']) for r in rows],device='cuda'))
        if self.family=='qwen':return self.model(**self.q.train_batch(self.tokenizer,rows),use_cache=False).loss
        if self.family=='llm':return self.model.lm(**self.model.inputs(self.stores['train'],rows,'cuda',targets=True),use_cache=False).loss
        target=tensor_batch([r['standard'] for r in rows],self.vocab,'cuda')
        if self.family=='text':
            field='dialect' if self.key in ('gru','transformer') else 'transcript'
            logits=self.model(tensor_batch([r[field] for r in rows],self.vocab,'cuda'),target[:,:-1])
        elif self.family=='xlsr':
            from xlsr_baselines import batch_features
            x,lengths=batch_features(self.stores['train'],rows,'cuda',pool=1 if self.kind=='ctc' else 2)
            if self.kind=='ctc':return ctcloss(self.model(x,lengths),lengths,rows,self.vocab)
            logits=self.model(x,lengths,target[:,:-1])
        else:
            from translation_trends import features,source
            x,lengths=features(self.stores['train'],rows,'cuda')
            src=source(rows,self.vocab,'cuda',True) if self.kind=='audio_text' else None
            logits,ctc,cl=self.model(x,lengths,target[:,:-1],src)
        loss=nn.functional.cross_entropy(logits.reshape(-1,len(self.chars)),target[:,1:].reshape(-1),ignore_index=PAD)
        if self.family=='trends' and ctc is not None:loss=loss+.3*ctcloss(ctc,cl,rows,self.vocab)
        return loss

    @torch.inference_mode()
    def validate(self,epoch):
        self.model.eval()
        if self.family=='classification':
            labels=[]
            for i in range(0,len(self.val),128):
                x=torch.stack([self.features['validation'][r['sample_id']] for r in self.val[i:i+128]]).cuda()
                labels.extend(self.model(x).argmax(-1).cpu().tolist())
            metrics=self.b.classification_metrics([self.b.LABELS.index(r['region']) for r in self.val],labels)
            return metrics['macro_f1'],[self.b.LABELS[x] for x in labels]
        if self.family=='text':out=predict(self.model,[r['transcript'] for r in self.val],self.vocab,self.chars,'cuda',32)
        elif self.family=='xlsr':
            from xlsr_baselines import infer,edit
            out=infer(self.model,self.stores['validation'],self.val,self.chars,'cuda',self.kind)
            if self.kind=='ctc':
                rules=json.loads((ROOT/'data/standardization_recording_v2/rules.json').read_text('utf-8'));out=[edit(t,rules,2,.8) for t in out]
        elif self.family=='trends':
            from translation_trends import infer
            out=infer(self.model,self.stores['validation'],self.val,self.chars,'cuda')
        elif self.family=='llm':out=self.model.infer(self.stores['validation'],self.val,'cuda')
        else:out=self.q.predict(self.tokenizer,self.model,self.val,self.folder/f'validation_epoch{epoch}.jsonl')
        return bleu([r['standard'] for r in self.val],out),out

def should_stop(history,delta,patience=8):
    significant=history[0]['score'];stale=0
    for record in history[1:]:
        if record['score']>significant+delta:significant=record['score'];stale=0
        else:stale+=1
    return stale>=patience

def main():
    p=argparse.ArgumentParser();p.add_argument('--model',choices=list(REGISTRY),required=True);p.add_argument('--smoke',action='store_true');a=p.parse_args()
    folder=OUT/(a.model+('_smoke' if a.smoke else ''));folder.mkdir(parents=True,exist_ok=True)
    if (folder/'complete.json').exists():print('COMPLETE',a.model,flush=True);return
    torch.set_num_threads(2);torch.manual_seed(20261210);random.seed(20261210);torch.cuda.set_per_process_memory_fraction(.9)
    task=Task(a.model,folder)
    if a.smoke:task.train=task.train[:4];task.val=task.val[:4];task.max_epochs=1
    params=[p for p in task.model.parameters() if p.requires_grad]
    optimizer=torch.optim.AdamW(params,lr=task.lr,weight_decay=.01)
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode='max',factor=.5,patience=2,threshold=task.delta,threshold_mode='abs',min_lr=task.lr/16)
    config=dict(model=a.model,family=task.family,source=str(task.source.relative_to(ROOT)),source_sha256=sha(task.source_file),train_n=len(task.train),validation_n=len(task.val),hashes=task.hashes,lr=task.lr,batch=task.batch,accumulation=task.accumulation,max_additional_epochs=task.max_epochs,patience=8,min_delta=task.delta,selection='Validation Macro F1' if a.model=='classification' else 'Validation BLEU',optimizer_reset=True,warm_start='previous selected weights',test_used=False,smoke=a.smoke,seed=20261210,termination_note='Maximum epoch is a budget limit, not evidence of convergence; early stopping is an operational validation plateau, not proof of global optimum.')
    if (folder/'config.json').exists():assert json.loads((folder/'config.json').read_text('utf-8'))==config
    atomic_json(folder/'config.json',config)
    history=[];epoch=1;offset=0;total=0.;seen=0
    def checkpoint():
        atomic_pt(folder/'recovery.pt',dict(weights=task.weights(),optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),epoch=epoch,offset=offset,total=total,seen=seen,history=history,rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(),python_rng=random.getstate()))
    def select(record,outputs):
        atomic_pt(folder/'best.pt',task.weights());atomic_json(folder/'selection.json',record)
        atomic_json(folder/'validation_predictions.json',[dict(sample_id=r['sample_id'],prediction=t) for r,t in zip(task.val,outputs)])
    if (folder/'recovery.pt').exists():
        state=torch.load(folder/'recovery.pt',map_location='cpu',weights_only=False);task.restore(state['weights']);optimizer.load_state_dict(state['optimizer']);scheduler.load_state_dict(state['scheduler'])
        epoch,offset,total,seen,history=[state[k] for k in ('epoch','offset','total','seen','history')]
        torch.set_rng_state(state['rng']);torch.cuda.set_rng_state(state['cuda_rng']);random.setstate(state['python_rng']);del state
    else:
        score,outputs=task.validate(0);record=dict(epoch=0,score=score,source_checkpoint=True);history=[record];select(record,outputs);scheduler.step(score);checkpoint()
    started=time.time()
    while epoch<=task.max_epochs and not should_stop(history,task.delta):
        task.mode_train();order=list(task.train);random.Random(20261210+epoch).shuffle(order);steps=math.ceil(len(order)/task.batch);optimizer.zero_grad(set_to_none=True)
        for step in range(offset,steps):
            rows=order[step*task.batch:(step+1)*task.batch];loss=task.loss(rows)
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite training loss')
            window=min(task.accumulation,steps-(step//task.accumulation)*task.accumulation)
            (loss/window).backward();total+=loss.item()*len(rows);seen+=len(rows)
            boundary=(step+1)%task.accumulation==0 or step+1==steps
            if boundary:
                nn.utils.clip_grad_norm_(params,1);optimizer.step();optimizer.zero_grad(set_to_none=True)
            offset=step+1
            if offset%160==0 or offset==steps:
                assert boundary;checkpoint();progress=dict(model=a.model,epoch=epoch,samples=seen,total=len(order),loss=total/seen,seconds=time.time()-started)
                atomic_json(folder/'progress.json',progress);print(json.dumps(progress),flush=True)
        score,outputs=task.validate(epoch);record=dict(epoch=epoch,score=score,train_loss=total/seen,lr=optimizer.param_groups[0]['lr'])
        if score>max(r['score'] for r in history):select(record,outputs)
        history.append(record);scheduler.step(score);epoch+=1;offset=0;total=0.;seen=0;checkpoint();atomic_json(folder/'history.json',history);print('VALIDATION',a.model,record,flush=True)
    reason='smoke_only' if a.smoke else 'validation_plateau' if should_stop(history,task.delta) else 'max_epoch_not_converged'
    atomic_json(folder/'complete.json',dict(reason=reason,additional_epochs=epoch-1,best=json.loads((folder/'selection.json').read_text('utf-8')),test_used=False,best_sha256=sha(folder/'best.pt')))

if __name__=='__main__':main()
