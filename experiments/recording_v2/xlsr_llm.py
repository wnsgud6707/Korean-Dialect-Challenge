"""Frozen XLS-R -> learned audio prefix -> Qwen, then q/v LoRA; no Whisper."""
import argparse,json,math,random,time
import torch
from torch import nn
from xlsr_baselines import ROOT,OUT,Features,examples,batch_features,save,sha,bleu,normalize
class LoRALinear(nn.Module):
    def __init__(self,base,rank=8):
        super().__init__();self.base=base;self.a=nn.Parameter(torch.empty(rank,base.in_features));self.b=nn.Parameter(torch.zeros(base.out_features,rank));self.dropout=nn.Dropout(.05)
        nn.init.kaiming_uniform_(self.a,a=math.sqrt(5))
    def forward(self,x):
        return self.base(x)+(nn.functional.linear(nn.functional.linear(self.dropout(x).float(),self.a),self.b)*2).to(x.dtype)
class AudioLLM(nn.Module):
    def __init__(self):
        super().__init__()
        from transformers import AutoTokenizer,AutoModelForCausalLM
        path=ROOT/'data/standardization_models/rewrite'
        self.tokenizer=AutoTokenizer.from_pretrained(path,local_files_only=True)
        self.lm=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation='sdpa')
        self.lm.generation_config.temperature=1.
        self.lm.generation_config.top_p=1.
        self.lm.generation_config.top_k=50
        self.lm.requires_grad_(False)
        self.adapter=nn.Sequential(nn.LayerNorm(1024),nn.Linear(1024,1536),nn.GELU(),nn.Linear(1536,1536))
        for layer in self.lm.model.layers:
            layer.self_attn.q_proj=LoRALinear(layer.self_attn.q_proj)
            layer.self_attn.v_proj=LoRALinear(layer.self_attn.v_proj)
        self.before=self.tokenizer.encode('<|im_start|>system\n음성의 뜻을 바꾸거나 내용을 추가하지 말고 표준어 문장만 출력하세요.<|im_end|>\n<|im_start|>user\n음성:',add_special_tokens=False)
        self.after=self.tokenizer.encode('\n<|im_end|>\n<|im_start|>assistant\n',add_special_tokens=False)
    def lora(self):
        return [p for n,p in self.lm.named_parameters() if n.endswith('.a') or n.endswith('.b')]
    def inputs(self,store,rows,device,targets=False):
        x,lengths=batch_features(store,rows,device,pool=4)
        audio=(self.adapter(x)*.1).to(torch.bfloat16)
        embed=self.lm.get_input_embeddings()
        before=embed(torch.tensor(self.before,device=device));after=embed(torch.tensor(self.after,device=device))
        arrays=[];labels=[]
        for i,r in enumerate(rows):
            prefix=torch.cat([before,audio[i,:lengths[i]],after],0)
            if targets:
                ids=self.tokenizer.encode(normalize(r['standard']),add_special_tokens=False)+[self.tokenizer.eos_token_id]
                token=torch.tensor(ids,device=device)
                arrays.append(torch.cat([prefix,embed(token)],0))
                labels.append(torch.cat([torch.full((len(prefix),),-100,device=device),token]))
            else:arrays.append(prefix)
        maximum=max(len(a) for a in arrays)
        padded=[];mask=[];gold=[]
        for i,a in enumerate(arrays):
            pad=maximum-len(a)
            padded.append(nn.functional.pad(a,(0,0,0,pad) if targets else (0,0,pad,0)))
            mask.append(torch.cat([torch.ones(len(a),device=device),torch.zeros(pad,device=device)]) if targets else torch.cat([torch.zeros(pad,device=device),torch.ones(len(a),device=device)]))
            if targets:gold.append(nn.functional.pad(labels[i],(0,pad),value=-100))
        result={'inputs_embeds':torch.stack(padded),'attention_mask':torch.stack(mask).long()}
        if targets:result['labels']=torch.stack(gold).long()
        return result
    def weights(self):
        return {k:v.detach().cpu() for k,v in self.state_dict().items() if k.startswith('adapter.') or k.endswith('.a') or k.endswith('.b')}
    @torch.inference_mode()
    def infer(self,store,rows,device,batch=8):
        self.eval();self.lm.gradient_checkpointing_disable();out=[]
        for i in range(0,len(rows),batch):
            data=self.inputs(store,rows[i:i+batch],device)
            ids=self.lm.generate(**data,max_new_tokens=160,do_sample=False,use_cache=True,pad_token_id=self.tokenizer.eos_token_id)
            out.extend(s.strip() for s in self.tokenizer.batch_decode(ids,skip_special_tokens=True))
            if i%400==0:print('LLM INFER',i,len(rows),flush=True)
        return out
def main():
    p=argparse.ArgumentParser();p.add_argument('--smoke',action='store_true');args=p.parse_args()
    torch.set_num_threads(2);torch.manual_seed(42);random.seed(42)
    if not torch.cuda.is_available():raise RuntimeError('GPU required for this experiment')
    torch.cuda.set_per_process_memory_fraction(.85);device='cuda'
    train,val=examples('train'),examples('validation');stores={s:Features(s) for s in ('train','validation')}
    assert set(stores['train'].index)=={r['sample_id'] for r in train} and set(stores['validation'].index)=={r['sample_id'] for r in val}
    folder=OUT/('llm_smoke' if args.smoke else 'llm');folder.mkdir(parents=True,exist_ok=False)
    if args.smoke:train,val=train[:4],val[:2]
    model=AudioLLM().to(device)
    qwen=json.loads((ROOT/'data/standardization_models/rewrite/receipt.json').read_text('utf-8'))
    config={'kind':'xlsr_audio_prefix_qwen','encoder_frozen':True,'lm':'Qwen2.5-1.5B-Instruct','lm_receipt':qwen,'stage1':'one epoch adapter alignment, LM frozen','stage2':'one epoch adapter + q/v LoRA rank8 alpha16','train_n':len(train),'val_n':len(val),'batch':2,'accumulation':8,'pool':4,'seed':42,'test_used':False,'selection':'full Validation BLEU','smoke':args.smoke}
    save(folder/'config.json',config);history=[];best=-1;started=time.perf_counter()
    for stage in (1,2):
        for parameter in model.lora():parameter.requires_grad_(stage==2)
        groups=[{'params':list(model.adapter.parameters()),'lr':.001 if stage==1 else .0001}]
        if stage==2:groups.append({'params':model.lora(),'lr':.0001})
        optimizer=torch.optim.AdamW(groups,weight_decay=.01)
        model.train();model.lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False});model.lm.config.use_cache=False
        order=list(train);random.Random(42+stage).shuffle(order);optimizer.zero_grad(set_to_none=True);total=0
        steps=(len(order)+1)//2
        for step,i in enumerate(range(0,len(order),2)):
            group=order[i:i+2]
            result=model.lm(**model.inputs(stores['train'],group,device,targets=True),use_cache=False)
            loss=result.loss
            if not torch.isfinite(loss):raise ValueError('Nonfinite LLM loss')
            window=min(8,steps-(step//8)*8)
            (loss/window).backward();total+=loss.item()*len(group)
            if (step+1)%8==0 or step+1==steps:
                nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1);optimizer.step();optimizer.zero_grad(set_to_none=True)
            if step%200==0:
                print('LLM TRAIN',stage,i,len(train),float(loss),flush=True)
                save(folder/'progress.json',{'stage':stage,'samples':i+len(group),'total':len(train),'seconds':time.perf_counter()-started})
            if step and step%1000==0:torch.save({'weights':model.weights(),'optimizer':optimizer.state_dict(),'stage':stage,'step':step},folder/'recovery.pt')
        outputs=model.infer(stores['validation'],val,device)
        metric=bleu([r['standard'] for r in val],outputs);record={'stage':stage,'loss':total/len(train),'validation_bleu':metric,'seconds':time.perf_counter()-started}
        history.append(record);save(folder/'history.json',history);print('LLM VALIDATION',record,flush=True)
        torch.save(model.weights(),folder/f'stage{stage}.pt')
        if metric>best:
            best=metric;torch.save(model.weights(),folder/'best.pt');save(folder/'selection.json',record)
            (folder/'validation_predictions.jsonl').write_text(''.join(json.dumps({'sample_id':r['sample_id'],'standard_text':t},ensure_ascii=False)+'\n' for r,t in zip(val,outputs)),encoding='utf-8')
    save(folder/'complete.json',{'best_validation_bleu':best,'test_used':False});print('DONE LLM',flush=True)
if __name__=='__main__':main()
