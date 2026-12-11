"""Non-Whisper baselines: frozen XLS-R + CTC or autoregressive standard text."""
import argparse,json,math,random,time,itertools,sys
from pathlib import Path
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence,pack_padded_sequence,pad_packed_sequence
from xlsr_features import ROOT,Features,read
from train_basic_translation import Translator,normalize,encode,decode,bleu,save,sha,PAD,BOS,EOS
from improve import edit
from text_metrics import error_rates
OUT=ROOT/'artifacts/xlsr_baselines_20261206'
def examples(split):
    base=ROOT/'data/expansion_v2/selection';p=base/f'{split}.jsonl'
    assert sha(p)==json.loads((base/'report.json').read_text('utf-8'))['manifests'][split]
    return read(p)
def batch_features(store,rows,device,pool=1):
    arrays=[]
    for r in rows:
        x=store.get(r['sample_id'])
        if pool>1:
            n=(-len(x))%pool
            if n:x=torch.cat([x,x[-1:].repeat(n,1)])
            x=x.reshape(-1,pool,1024).mean(1)
        arrays.append(x)
    return pad_sequence(arrays,batch_first=True).to(device),torch.tensor([len(x) for x in arrays],device=device)
class CTC(nn.Module):
    def __init__(self,n):
        super().__init__();self.proj=nn.Sequential(nn.LayerNorm(1024),nn.Linear(1024,256),nn.GELU())
        self.rnn=nn.GRU(256,256,num_layers=2,bidirectional=True,batch_first=True,dropout=.1)
        self.out=nn.Linear(512,n)
    def forward(self,x,lengths):
        packed=pack_padded_sequence(self.proj(x),lengths.cpu(),batch_first=True,enforce_sorted=False)
        x,_=self.rnn(packed);x,_=pad_packed_sequence(x,batch_first=True,total_length=x.batch_sizes.numel())
        return self.out(x)
class SpeechDecoder(nn.Module):
    def __init__(self,n):
        super().__init__();self.text=Translator(n,'transformer',192);self.project=nn.Sequential(nn.LayerNorm(1024),nn.Linear(1024,192))
    def memory(self,x,lengths):
        mask=torch.arange(x.shape[1],device=x.device)[None,:]>=lengths[:,None]
        x=self.project(x)+self.text.position[:x.shape[1]]
        return self.text.encoder(x,src_key_padding_mask=mask),mask
    def forward(self,x,lengths,tgt):
        memory,mask=self.memory(x,lengths)
        return self.text.decode(tgt,memory,mask,None)[0]
    @torch.inference_mode()
    def generate(self,x,lengths):
        memory,mask=self.memory(x,lengths);tokens=torch.full((len(x),1),BOS,device=x.device,dtype=torch.long);done=torch.zeros(len(x),device=x.device,dtype=torch.bool)
        for _ in range(128):
            scores=self.text.decode(tokens,memory,mask,None)[0][:,-1];scores[:,PAD]=scores[:,BOS]=float('-inf')
            nxt=scores.argmax(-1).masked_fill(done,EOS);tokens=torch.cat([tokens,nxt[:,None]],1);done|=nxt.eq(EOS)
            if done.all():break
        return tokens[:,1:].cpu().tolist()
def infer(model,store,rows,chars,device,kind,batch=16):
    model.eval();output=[]
    with torch.inference_mode():
        for i in range(0,len(rows),batch):
            group=rows[i:i+batch];x,lengths=batch_features(store,group,device,pool=2 if kind=='direct' else 1)
            if kind=='ctc':
                ids=model(x,lengths).argmax(-1).cpu().tolist()
                output.extend(''.join(chars[c] if c>=4 else '\ufffd' for c,_ in itertools.groupby(seq[:n]) if c!=PAD and c not in (BOS,EOS)) for seq,n in zip(ids,lengths.tolist()))
            else:output.extend(decode(seq,chars) for seq in model.generate(x,lengths))
    return output
def main():
    p=argparse.ArgumentParser();p.add_argument('--kind',choices=['ctc','direct'],required=True);p.add_argument('--epochs',type=int,default=16);p.add_argument('--smoke',action='store_true');p.add_argument('--conformer',action='store_true');args=p.parse_args()
    torch.set_num_threads(2);torch.manual_seed(42);random.seed(42)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    if device=='cuda':torch.cuda.set_per_process_memory_fraction(.8)
    train,val=examples('train'),examples('validation');stores={s:Features(s) for s in ('train','validation')}
    assert set(stores['train'].index)=={r['sample_id'] for r in train} and set(stores['validation'].index)=={r['sample_id'] for r in val}
    assert not {r['sample_id'] for r in train}&{r['sample_id'] for r in val}
    chars=['<pad>','<bos>','<eos>','<unk>']+sorted(set(''.join(normalize(r[k]) for r in train for k in ('dialect','standard'))));vocab={c:i for i,c in enumerate(chars)}
    folder=OUT/(('conformer_' if args.conformer else '')+args.kind+('_smoke' if args.smoke else ''));folder.mkdir(parents=True,exist_ok=False)
    if args.smoke:train,val=train[:64],val[:16]
    model=(CTC(len(chars)) if args.kind=='ctc' else SpeechDecoder(len(chars))).to(device)
    if args.conformer:
        from conformer_models import build
        model=build(args.kind,len(chars)).to(device)
    config={'kind':args.kind,'encoder':'facebook/wav2vec2-xls-r-300m','encoder_frozen':True,'target':'dialect' if args.kind=='ctc' else 'standard','seed':42,'epochs':args.epochs,'batch':16,'lr':.0003,'train_n':len(train),'val_n':len(val),'parameters':sum(p.numel() for p in model.parameters()),'selection':'Validation pipeline BLEU','test_used':False,'feature_pool':2 if args.kind=='direct' else 1}
    config['conformer']=args.conformer
    if args.conformer:config['architecture']={'layers':2,'width':192,'heads':4,'ffn':768,'conv_kernel':15,'position':'absolute sinusoidal','conv_normalization':'frame LayerNorm','reference':'https://arxiv.org/abs/2005.08100','exact_paper_reproduction':False}
    save(folder/'config.json',config);save(folder/'vocab.json',chars)
    rules=json.loads((ROOT/'data/standardization_recording_v2/rules.json').read_text('utf-8'))
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=.01);history=[];best=-1;started=time.perf_counter()
    for epoch in range(args.epochs):
        model.train();order=list(train);random.Random(42+epoch).shuffle(order);total=0
        for i in range(0,len(order),16):
            group=order[i:i+16];x,lengths=batch_features(stores['train'],group,device,pool=config['feature_pool']);optimizer.zero_grad(set_to_none=True)
            if args.kind=='ctc':
                targets=[torch.tensor(encode(r['dialect'],vocab)[1:-1],device=device,dtype=torch.long) for r in group]
                tl=torch.tensor([len(t) for t in targets],device=device)
                # Zero-infinity would silently drop impossible targets; fail instead.
                assert all(int(n)>=len(t)+int((t[1:]==t[:-1]).sum()) for n,t in zip(lengths,targets))
                logits=model(x,lengths).log_softmax(-1).transpose(0,1)
                loss=nn.functional.ctc_loss(logits,torch.cat(targets),lengths,tl,blank=PAD,zero_infinity=False)
            else:
                tgt=pad_sequence([torch.tensor(encode(r['standard'],vocab)) for r in group],batch_first=True,padding_value=PAD).to(device)
                logits=model(x,lengths,tgt[:,:-1]);loss=nn.functional.cross_entropy(logits.reshape(-1,len(chars)),tgt[:,1:].reshape(-1),ignore_index=PAD)
            if not torch.isfinite(loss):raise ValueError('Nonfinite loss')
            loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1);optimizer.step();total+=loss.item()*len(group)
        text=infer(model,stores['validation'],val,chars,device,args.kind)
        output=[edit(t,rules,2,.8) for t in text] if args.kind=='ctc' else text
        metric=bleu([r['standard'] for r in val],output)
        record={'epoch':epoch+1,'train_loss':total/len(train),'validation_bleu':metric,'seconds':time.perf_counter()-started}
        if args.kind=='ctc':record['dialect_cer']=error_rates([r['dialect'] for r in val],text)['cer']
        history.append(record);save(folder/'history.json',history);print(args.kind,record,flush=True)
        if metric>best:
            best=metric;torch.save(model.state_dict(),folder/'best.pt');save(folder/'selection.json',record)
            (folder/'validation_predictions.jsonl').write_text(''.join(json.dumps({'sample_id':r['sample_id'],'standard_text':t,'transcript':raw},ensure_ascii=False)+'\n' for r,t,raw in zip(val,output,text)),encoding='utf-8')
        torch.save({'model':model.state_dict(),'optimizer':optimizer.state_dict(),'epoch':epoch+1},folder/'last.pt')
    save(folder/'complete.json',{'best_validation_bleu':best,'test_used':False});print('DONE',args.kind,flush=True)
if __name__=='__main__':main()
