"""Character pointer-generator adaptation; Validation-only architecture comparison."""
import json,math,random,time
import torch
from torch import nn
from train_basic_translation import ROOT,Translator,PAD,BOS,EOS,UNK,read,save,sha,tensor_batch,predict,bleu

class CopyTranslator(Translator):
    def __init__(self,n):
        super().__init__(n,'transformer')
        self.copy_query=nn.Linear(self.width,self.width,bias=False)
        self.copy_key=nn.Linear(self.width,self.width,bias=False)
        self.gate=nn.Linear(self.width*3,1)
        nn.init.zeros_(self.gate.weight);nn.init.constant_(self.gate.bias,2.)
    def encode(self,src):
        memory,mask,_=super().encode(src)
        return memory,mask,src
    def decode(self,tgt,memory,mask,src):
        causal=torch.ones(tgt.shape[1],tgt.shape[1],dtype=torch.bool,device=tgt.device).triu(1)
        embedded=self.embed(tgt)
        hidden=self.decoder(embedded,memory,tgt_mask=causal,tgt_key_padding_mask=tgt.eq(PAD),memory_key_padding_mask=mask)
        scores=self.copy_query(hidden)@self.copy_key(memory).transpose(1,2)/math.sqrt(self.width)
        forbidden=mask|src.eq(BOS)|src.eq(UNK)
        att=scores.masked_fill(forbidden[:,None,:],float('-inf')).softmax(-1)
        context=att@memory
        gate=self.gate(torch.cat([hidden,context,self.embedding(tgt)],-1)).sigmoid()
        distribution=gate*self.output(hidden).softmax(-1)
        distribution=distribution.scatter_add(2,src[:,None,:].expand(-1,tgt.shape[1],-1),(1-gate)*att)
        return distribution.clamp_min(1e-9).log(),src

def main():
    torch.set_num_threads(2);torch.manual_seed(42);random.seed(42)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    if device=='cuda':torch.cuda.set_per_process_memory_fraction(.8)
    source=ROOT/'artifacts/basic_translation_20261202/transformer_asr_aware_20261204'
    out=ROOT/'artifacts/copy_translation_20261206';out.mkdir(exist_ok=False)
    (out/'training_source.py').write_text(__import__('pathlib').Path(__file__).read_text('utf-8'),encoding='utf-8')
    chars=json.loads((source/'vocab.json').read_text('utf-8'));vocab={c:i for i,c in enumerate(chars)}
    base=ROOT/'data/expansion_v2/selection';lock=json.loads((base/'report.json').read_text('utf-8'))
    for s in ('train','validation'):assert sha(base/f'{s}.jsonl')==lock['manifests'][s]
    train,val=read(base/'train.jsonl'),read(base/'validation.jsonl')
    cache=ROOT/'data/asr_aware_translation_20261204/train_asr.jsonl'
    assert sha(cache)==json.loads((source/'config.json').read_text('utf-8'))['train_asr_sha256']
    asr={r['sample_id']:r['transcript'] for r in read(cache)}
    assert set(asr)=={r['sample_id'] for r in train}
    va={r['sample_id']:r['transcript'] for r in read(ROOT/'data/standardization_recording_v2/asr_turbo_validation.jsonl')}
    assert set(va)=={r['sample_id'] for r in val}
    inputs=[va[r['sample_id']] for r in val];refs=[r['standard'] for r in val]
    from bleurt_pytorch import BleurtTokenizer,BleurtForSequenceClassification
    name='lucadiliello/BLEURT-20';revision='e22b9eb071dcb939da9fff08b20a7e746c72a830';cachedir=str(ROOT/'data/metric_models')
    tok=BleurtTokenizer.from_pretrained(name,revision=revision,cache_dir=cachedir,local_files_only=True)
    judge=BleurtForSequenceClassification.from_pretrained(name,revision=revision,cache_dir=cachedir,local_files_only=True).to(device).eval()
    def semantics(hyps):
        vals=[]
        for i in range(0,len(refs),8):
            x=tok(refs[i:i+8],hyps[i:i+8],padding=True,truncation=False,return_tensors='pt');assert x['input_ids'].shape[1]<=512
            with torch.inference_mode():vals.extend(judge(**{k:v.to(device) for k,v in x.items()}).logits.flatten().cpu().tolist())
        return sum(vals)/len(vals)
    prev={r['sample_id']:r['standard_text'] for r in read(source/'validation_predictions.jsonl')}
    control={'bleu':bleu(refs,[prev[r['sample_id']] for r in val]),'bleurt':semantics([prev[r['sample_id']] for r in val])}
    protocol={'source_checkpoint_sha256':sha(source/'best.pt'),'seed':42,'epochs':4,'batch_size':32,'lr':.00005,'selection':'highest Validation BLEURT with BLEU >= initial ASR-aware Transformer; improvement requires BLEURT > initial model','test_used':False,'control':control,'reference':'https://aclanthology.org/P17-1099/','adaptation':'character copy head on Transformer; fixed vocabulary; no coverage mechanism; not original paper reproduction'}
    save(out/'protocol.json',protocol);save(out/'vocab.json',chars);print('CONTROL',control,flush=True)
    initial=torch.load(source/'best.pt',map_location='cpu',weights_only=True)
    for kind in ('continued','copy'):
        torch.manual_seed(42)
        model=(CopyTranslator(len(chars)) if kind=='copy' else Translator(len(chars),'transformer'))
        missing=model.load_state_dict(initial,strict=kind!='copy')
        if kind=='copy':assert set(missing.missing_keys)=={'copy_query.weight','copy_key.weight','gate.weight','gate.bias'} and not missing.unexpected_keys
        model=model.to(device);optimizer=torch.optim.AdamW(model.parameters(),lr=.00005,weight_decay=.01)
        folder=out/kind;folder.mkdir();history=[];best=-float('inf');started=time.perf_counter()
        for epoch in range(4):
            model.train();order=list(train);random.Random(42+epoch).shuffle(order);total=0;count=0
            for i in range(0,len(order),32):
                batch=order[i:i+32];src=tensor_batch([asr[r['sample_id']] for r in batch],vocab,device);tgt=tensor_batch([r['standard'] for r in batch],vocab,device)
                optimizer.zero_grad(set_to_none=True);output=model(src,tgt[:,:-1])
                loss=(nn.functional.nll_loss if kind=='copy' else nn.functional.cross_entropy)(output.reshape(-1,len(chars)),tgt[:,1:].reshape(-1),ignore_index=PAD)
                if not torch.isfinite(loss):raise ValueError('Non-finite loss')
                loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step()
                n=int(tgt[:,1:].ne(PAD).sum());total+=loss.item()*n;count+=n
            hyps=predict(model,inputs,vocab,chars,device,batch_size=32)
            metrics={'epoch':epoch+1,'loss':total/count,'bleu':bleu(refs,hyps),'bleurt':semantics(hyps),'seconds':time.perf_counter()-started}
            history.append(metrics);save(folder/'history.json',history);print(kind,metrics,flush=True)
            if metrics['bleu']>=control['bleu'] and metrics['bleurt']>best:
                best=metrics['bleurt'];torch.save(model.state_dict(),folder/'best.pt');save(folder/'selection.json',metrics)
                (folder/'validation_predictions.jsonl').write_text(''.join(json.dumps({'sample_id':r['sample_id'],'standard_text':h},ensure_ascii=False)+'\n' for r,h in zip(val,hyps)),encoding='utf-8')
            torch.save(model.state_dict(),folder/'last.pt')
        del model,optimizer
        if device=='cuda':torch.cuda.empty_cache()
    save(out/'complete.json',{'complete':True,'test_used':False});print('DONE validation comparison',flush=True)
if __name__=='__main__':main()
