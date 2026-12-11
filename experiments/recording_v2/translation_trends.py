"""Speech translation adaptations, not exact reproductions of named papers.

Four controlled arms: log-Mel Conformer, Whisper-Conformer, joint ASR/ST,
and speech+predicted-transcript translation with transcript dropout/masking.
Only Train targets supervise; Validation BLEU selects each checkpoint.
"""
import argparse,json,random,time
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from translation_features import Store
from xlsr_baselines import examples,ROOT
from conformer_models import Block
from train_basic_translation import Translator,encode,decode,normalize,bleu,save,sha,PAD,BOS,EOS,UNK,read
OUT=ROOT/'artifacts/translation_trends_20261209'
KINDS=['mel_conformer','whisper_conformer','joint_asr_st','audio_text']

def transcripts(split):
    paths={'train':'data/asr_aware_translation_20261204/train_asr.jsonl','validation':'data/standardization_recording_v2/asr_turbo_validation.jsonl'}
    p=ROOT/paths[split]
    rows=read(p);assert len({r['sample_id'] for r in rows})==len(rows)
    return {r['sample_id']:r['transcript'] for r in rows},sha(p)

def features(store,rows,device):
    xs=[store.get(r['sample_id']) for r in rows]
    # Per-utterance normalization uses only the input utterance, never split statistics.
    if store.front=='mel':xs=[(x-x.mean(0))/(x.std(0,unbiased=False)+1e-5) for x in xs]
    return pad_sequence(xs,batch_first=True).to(device),torch.tensor([len(x) for x in xs],device=device)

def tokens(rows,vocab,device,key):
    return pad_sequence([torch.tensor(encode(r[key],vocab),dtype=torch.long) for r in rows],batch_first=True,padding_value=PAD).to(device)

class Model(nn.Module):
    def __init__(self,n,kind):
        super().__init__();self.kind=kind;self.text=Translator(n,'transformer',192)
        # Remove the unused text encoder; audio-text fusion uses shared Conformer memory.
        self.text.encoder=nn.Identity()
        width=128 if kind=='mel_conformer' else 1280
        self.project=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,192))
        self.subsample=nn.ModuleList([nn.Conv1d(192,192,3,stride=2,padding=1) for _ in range(2)] if kind=='mel_conformer' else [])
        self.blocks=nn.ModuleList([Block() for _ in range(4)])
        self.ctc=nn.Linear(192,n) if kind=='joint_asr_st' else None
        self.modality=nn.Parameter(torch.zeros(2,192)) if kind=='audio_text' else None

    def memory(self,x,lengths,src=None):
        x=self.project(x)
        for conv in self.subsample:
            mask=torch.arange(x.shape[1],device=x.device)[None,:]>=lengths[:,None]
            x=x.masked_fill(mask[:,:,None],0)
            x=nn.functional.silu(conv(x.transpose(1,2)).transpose(1,2));lengths=(lengths+1)//2
        mask=torch.arange(x.shape[1],device=x.device)[None,:]>=lengths[:,None]
        x=x+self.text.position[:x.shape[1]]
        for block in self.blocks:x=block(x,mask)
        audio=x
        if self.kind=='audio_text':
            assert src is not None
            embedded=self.text.embed(src)+self.modality[1]
            x=torch.cat([x+self.modality[0],embedded],1);mask=torch.cat([mask,src.eq(PAD)],1)
        return x,mask,audio,lengths

    def forward(self,x,lengths,tgt,src=None):
        memory,mask,audio,lengths=self.memory(x,lengths,src)
        return self.text.decode(tgt,memory,mask,None)[0],self.ctc(audio) if self.ctc is not None else None,lengths

    @torch.inference_mode()
    def generate(self,x,lengths,src=None):
        memory,mask,_,_=self.memory(x,lengths,src)
        result=torch.full((len(x),1),BOS,device=x.device,dtype=torch.long);done=torch.zeros(len(x),device=x.device,dtype=torch.bool)
        for _ in range(128):
            score=self.text.decode(result,memory,mask,None)[0][:,-1];score[:,PAD]=score[:,BOS]=-float('inf')
            nxt=score.argmax(-1).masked_fill(done,EOS);result=torch.cat([result,nxt[:,None]],1);done|=nxt.eq(EOS)
            if done.all():break
        return result[:,1:].cpu().tolist()

def source(rows,vocab,device,augment=False):
    src=tokens(rows,vocab,device,'transcript')
    if augment:
        for row in src:
            if random.random()<.3:row.fill_(PAD)
            else:
                mask=(torch.rand(row.shape,device=device)<.15)&row.ge(4);row[mask]=UNK
    return src

def infer(model,store,rows,chars,device,batch=16):
    model.eval();vocab={c:i for i,c in enumerate(chars)};out=[]
    for i in range(0,len(rows),batch):
        group=rows[i:i+batch];x,lengths=features(store,group,device)
        src=source(group,vocab,device) if model.kind=='audio_text' else None
        out.extend(decode(t,chars) for t in model.generate(x,lengths,src))
    return out

def main():
    p=argparse.ArgumentParser();p.add_argument('--kind',choices=KINDS,required=True);p.add_argument('--epochs',type=int,default=16);p.add_argument('--smoke',action='store_true');a=p.parse_args()
    torch.set_num_threads(2);torch.manual_seed(42);random.seed(42);torch.cuda.set_per_process_memory_fraction(.8);device='cuda'
    train,val=examples('train'),examples('validation');front='mel' if a.kind=='mel_conformer' else 'whisper'
    stores={s:Store(s,front) for s in ('train','validation')}
    for split,rows in [('train',train),('validation',val)]:assert set(stores[split].index)=={r['sample_id'] for r in rows}
    hashes={}
    if a.kind=='audio_text':
        for split,rows in [('train',train),('validation',val)]:
            ts,hashes[split]=transcripts(split);assert set(ts)=={r['sample_id'] for r in rows}
            for r in rows:r['transcript']=ts[r['sample_id']]
    chars=['<pad>','<bos>','<eos>','<unk>']+sorted(set(''.join(normalize(r[k]) for r in train for k in ('dialect','standard'))));vocab={c:i for i,c in enumerate(chars)}
    if a.smoke:train,val=train[:64],val[:16]
    folder=OUT/(a.kind+('_smoke' if a.smoke else ''));folder.mkdir(parents=True,exist_ok=True)
    if (folder/'complete.json').exists():print('Already complete',a.kind);return
    model=Model(len(chars),a.kind).to(device);optimizer=torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=.01)
    config={'kind':a.kind,'epochs':a.epochs,'train_n':len(train),'val_n':len(val),'seed':42,'batch':16,'lr':.0003,'conformer_layers':4,'width':192,'kernel':15,'position':'absolute','conv_norm':'frame LayerNorm','frontend':front,'pretrained_encoder':front=='whisper','encoder_frozen':front=='whisper','xlsr_used':False,'ctc_weight':.3 if a.kind=='joint_asr_st' else 0,'text_dropout':.3 if a.kind=='audio_text' else 0,'text_mask':.15 if a.kind=='audio_text' else 0,'transcript_hashes':hashes,'selection':'Validation BLEU','test_used':False,'parameters':sum(x.numel() for x in model.parameters())}
    if (folder/'config.json').exists():assert json.loads((folder/'config.json').read_text('utf-8'))==config
    save(folder/'config.json',config);save(folder/'vocab.json',chars)
    history=[];best=-1;start=0;elapsed=0
    if (folder/'last.pt').exists():
        state=torch.load(folder/'last.pt',map_location='cpu',weights_only=False);model.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer']);start=state['epoch'];torch.set_rng_state(state['rng']);torch.cuda.set_rng_state(state['cuda_rng']);history=json.loads((folder/'history.json').read_text('utf-8'))[:start];best=max(r['validation_bleu'] for r in history);elapsed=history[-1]['seconds']
    started=time.perf_counter()
    for epoch in range(start,a.epochs):
        model.train();random.seed(42+epoch);order=list(train);random.shuffle(order);total=0
        for i in range(0,len(order),16):
            rows=order[i:i+16];x,lengths=features(stores['train'],rows,device);target=tokens(rows,vocab,device,'standard');src=source(rows,vocab,device,True) if a.kind=='audio_text' else None
            optimizer.zero_grad(set_to_none=True);logits,ctc,ctclen=model(x,lengths,target[:,:-1],src)
            loss=nn.functional.cross_entropy(logits.reshape(-1,len(chars)),target[:,1:].reshape(-1),ignore_index=PAD)
            if ctc is not None:
                labels=[torch.tensor(encode(r['dialect'],vocab)[1:-1],device=device,dtype=torch.long) for r in rows]
                assert all(int(n)>=len(t)+int((t[1:]==t[:-1]).sum()) for n,t in zip(ctclen,labels))
                loss=loss+.3*nn.functional.ctc_loss(ctc.log_softmax(-1).transpose(0,1),torch.cat(labels),ctclen,torch.tensor([len(t) for t in labels],device=device),blank=PAD,zero_infinity=False)
            if not torch.isfinite(loss):raise ValueError('Nonfinite training loss')
            loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1);optimizer.step();total+=loss.item()*len(rows)
        outputs=infer(model,stores['validation'],val,chars,device);score=bleu([r['standard'] for r in val],outputs)
        record={'epoch':epoch+1,'loss':total/len(train),'validation_bleu':score,'seconds':elapsed+time.perf_counter()-started};history.append(record);save(folder/'history.json',history);print(a.kind,record,flush=True)
        if score>best:
            best=score;torch.save(model.state_dict(),folder/'best.pt');save(folder/'selection.json',record)
            (folder/'validation_predictions.jsonl').write_text(''.join(json.dumps({'sample_id':r['sample_id'],'standard_text':t},ensure_ascii=False)+'\n' for r,t in zip(val,outputs)),encoding='utf-8')
        torch.save({'epoch':epoch+1,'model':model.state_dict(),'optimizer':optimizer.state_dict(),'rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state()},folder/'last.pt')
    save(folder/'complete.json',{'best_validation_bleu':best,'test_used':False})
if __name__=='__main__':main()
