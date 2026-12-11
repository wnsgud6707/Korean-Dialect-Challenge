"""Pinned Qwen3-8B NF4/LoRA standardization; actual ASR inputs, no audio prefix.
All checkpoint choices use full Validation BLEU, including the untuned base.
"""
import argparse,json,random,time,math,gc,re,os,shutil
from pathlib import Path
import torch
from transformers import AutoTokenizer,AutoModelForCausalLM,BitsAndBytesConfig
from peft import LoraConfig,get_peft_model,prepare_model_for_kbit_training,get_peft_model_state_dict,set_peft_model_state_dict
from xlsr_baselines import examples,ROOT
from train_basic_translation import read,save,sha,normalize,bleu
OUT=ROOT/'artifacts/qwen3_standardization_20261210'
MODEL=ROOT/'data/standardization_models/qwen3_8b'
SYSTEM='한국어 방언 전사문을 표준어로 바꾸세요. 원문의 의미, 부정 표현, 수량, 이름을 보존하세요. 내용을 추측해서 추가하거나 요약하지 마세요. 변환한 문장만 출력하세요.'

def prompt(tok,text):
    return tok.apply_chat_template([{'role':'system','content':SYSTEM},{'role':'user','content':text}],tokenize=False,add_generation_prompt=True,enable_thinking=False)

def load():
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True);tok.pad_token=tok.eos_token
    quant=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.bfloat16)
    model=AutoModelForCausalLM.from_pretrained(MODEL,local_files_only=True,quantization_config=quant,torch_dtype=torch.bfloat16,device_map={'':0},attn_implementation='sdpa')
    # Keep large embeddings/output head BF16. PEFT's generic preparation casts
    # these to FP32 and temporarily exceeds this GPU's memory during conversion.
    # Native Qwen RMSNorm already calculates variance in FP32 internally. Keep
    # its weights BF16 too: FP32 q/k norm weights promote SDPA queries to FP32.
    # Freeze the quantized base and train FP32 LoRA.
    model.requires_grad_(False)
    for module in model.modules():
        if module.__class__.__name__.endswith('RMSNorm'):module.to(torch.bfloat16)
    torch.cuda.empty_cache()
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    model=get_peft_model(model,LoraConfig(r=8,lora_alpha=16,lora_dropout=.05,target_modules=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj'],task_type='CAUSAL_LM'))
    model.generation_config.temperature=1.;model.generation_config.top_p=1.;model.generation_config.top_k=50
    return tok,model

def train_batch(tok,rows):
    seqs=[];labels=[]
    for r in rows:
        prefix=tok.encode(prompt(tok,r['transcript']),add_special_tokens=False)
        target=tok.encode(normalize(r['standard']),add_special_tokens=False)+[tok.eos_token_id]
        assert len(prefix)+len(target)<=512,'Do not silently truncate training pairs'
        seqs.append(prefix+target);labels.append([-100]*len(prefix)+target)
    n=max(map(len,seqs))
    return {'input_ids':torch.tensor([s+[tok.pad_token_id]*(n-len(s)) for s in seqs],device='cuda'),
            'attention_mask':torch.tensor([[1]*len(s)+[0]*(n-len(s)) for s in seqs],device='cuda'),
            'labels':torch.tensor([s+[-100]*(n-len(s)) for s in labels],device='cuda')}

@torch.inference_mode()
def predict(tok,model,rows,path):
    model.eval();model.gradient_checkpointing_disable();tok.padding_side='left'
    done=read(path) if path.exists() else []
    assert [r['sample_id'] for r in done]==[r['sample_id'] for r in rows[:len(done)]]
    outputs=[r['standard_text'] for r in done]
    with path.open('a',encoding='utf-8') as f:
        for i in range(len(done),len(rows),4):
            group=rows[i:i+4];batch=tok([prompt(tok,r['transcript']) for r in group],padding=True,return_tensors='pt',add_special_tokens=False).to('cuda')
            ids=model.generate(**batch,max_new_tokens=192,do_sample=False,use_cache=True,pad_token_id=tok.pad_token_id,eos_token_id=tok.eos_token_id)[:,batch.input_ids.shape[1]:]
            for r,t,tokens in zip(group,tok.batch_decode(ids,skip_special_tokens=True),ids):
                t=t.strip();outputs.append(t)
                f.write(json.dumps({'sample_id':r['sample_id'],'standard_text':t,'hit_token_limit':len(tokens)==192 and not tokens.eq(tok.eos_token_id).any().item()},ensure_ascii=False)+'\n')
            f.flush()
            if i%200==0:print('PREDICT',path.name,i+len(group),len(rows),flush=True)
    return outputs

def main():
    p=argparse.ArgumentParser();p.add_argument('--smoke',action='store_true');p.add_argument('--resume',action='store_true');a=p.parse_args()
    torch.set_num_threads(2);torch.manual_seed(42);random.seed(42);torch.cuda.set_per_process_memory_fraction(.9)
    folder=OUT/('smoke' if a.smoke else 'full');folder.mkdir(parents=True,exist_ok=True)
    if (folder/'complete.json').exists():print('ALREADY COMPLETE');return
    if (folder/'config.json').exists() and not a.resume:raise RuntimeError('Incomplete run exists; use --resume after inspecting recovery.pt')
    if a.resume:assert (folder/'recovery.pt').exists() and (folder/'config.json').exists()
    train,val=examples('train'),examples('validation');hashes={}
    for split,rows,file in [('train',train,'data/asr_aware_translation_20261204/train_asr.jsonl'),('validation',val,'data/standardization_recording_v2/asr_turbo_validation.jsonl')]:
        path=ROOT/file;hashes[split]=sha(path);asr={r['sample_id']:r['transcript'] for r in read(path)};assert set(asr)=={r['sample_id'] for r in rows}
        for r in rows:r['transcript']=asr[r['sample_id']]
    if a.smoke:train,val=train[:16],val[:8]
    tok,model=load();epochs=1 if a.smoke else 2
    config={'model':json.loads((MODEL/'receipt.json').read_text('utf-8')),'train_n':len(train),'val_n':len(val),'epochs':epochs,'batch':2,'accumulation':8,'seed':42,'lr':.0001,'lora_rank':8,'lora_alpha':16,'quantization':'NF4 double quantization BF16 compute','thinking':False,'system':SYSTEM,'selection':'Full Validation BLEU, base and epoch checkpoints','asr_hashes':hashes,'test_used':False}
    config['precision_policy']='NF4 frozen linear weights; native BF16 embeddings/head/norm weights; Qwen RMSNorm internal FP32 variance; FP32 LoRA'
    if a.resume:assert json.loads((folder/'config.json').read_text('utf-8'))==config,'Resume config differs'
    else:save(folder/'config.json',config)
    review=[];seen=set()
    for label,pattern in [('negation',r'않|없|못|안 '),('numbers',r'\d'),('place_names',r'서울|부산|제주|강릉|대구|광주')]:
        for r in [x for x in val if re.search(pattern,x['standard'])][:12]:
            if r['sample_id'] not in seen:review.append(dict(r,review_category=label));seen.add(r['sample_id'])
    save(folder/'validation_review_ids.json',[{'sample_id':r['sample_id'],'category':r['review_category']} for r in review])
    base=predict(tok,model,val,folder/'validation_base.jsonl');best=bleu([r['standard'] for r in val],base)
    selected={'epoch':0,'validation_bleu':best}
    if a.resume:
        selected=json.loads((folder/'selection.json').read_text('utf-8'));best=selected['validation_bleu']
    else:save(folder/'selection.json',selected);model.save_pretrained(folder/'best')
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.0001,weight_decay=.01)
    history=[selected];started=time.perf_counter();first_epoch=0;first_step=0;loss_sum=0.;loss_n=0
    if a.resume:
        state=torch.load(folder/'recovery.pt',map_location='cpu',weights_only=False)
        first_epoch=state['epoch']-1;first_step=state['step'];assert 0<=first_epoch<epochs and (first_step%8==0 or first_step==math.ceil(len(train)/2))
        assert all(torch.isfinite(t).all() for t in state['adapter'].values())
        loaded=set_peft_model_state_dict(model,state['adapter']);assert not loaded.unexpected_keys and not any('lora_' in k for k in loaded.missing_keys)
        optimizer.load_state_dict(state['optimizer']);loss_sum=state.get('loss_sum',0.);loss_n=state.get('loss_n',0)
        if 'rng' in state:torch.set_rng_state(state['rng']);torch.cuda.set_rng_state(state['cuda_rng'])
        hp=folder/'history.json'
        if hp.exists():history=[r for r in json.loads(hp.read_text('utf-8')) if r['epoch']<=first_epoch]
        backup=folder/'recovery_before_resume.pt'
        if not backup.exists():shutil.copy2(folder/'recovery.pt',backup)
        save(folder/'resume_receipt.json',{'epoch':first_epoch+1,'step':first_step,'samples':min(first_step*2,len(train)),'checkpoint_sha256':sha(folder/'recovery.pt'),'rng_restored':'rng' in state,'note':'Legacy checkpoint has no RNG or loss accumulator; optimizer and weights restored, dropout trajectory restarts; loss covers resumed segment only.' if 'rng' not in state else 'Full checkpoint state restored'})
        print('RESUMED',first_epoch+1,first_step,'microbatches',flush=True);del state
    for epoch in range(first_epoch,epochs):
        model.train();model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False});model.config.use_cache=False
        order=list(train);random.Random(42+epoch).shuffle(order);steps=math.ceil(len(order)/2);total=loss_sum if epoch==first_epoch else 0.;seen=loss_n if epoch==first_epoch else 0;optimizer.zero_grad(set_to_none=True)
        for step,i in enumerate(range(0,len(order),2)):
            if epoch==first_epoch and step<first_step:continue
            group=order[i:i+2];loss=model(**train_batch(tok,group),use_cache=False).loss
            if not torch.isfinite(loss):raise ValueError('Nonfinite loss')
            window=min(8,steps-(step//8)*8);(loss/window).backward();total+=loss.item()*len(group);seen+=len(group)
            if (step+1)%8==0 or step+1==steps:
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1);optimizer.step();optimizer.zero_grad(set_to_none=True)
            if step%100==0:
                progress={'epoch':epoch+1,'samples':i+len(group),'total':len(train),'loss':loss.item(),'seconds':time.perf_counter()-started};save(folder/'progress.json',progress);print(progress,flush=True)
            if (step+1)%160==0 or step+1==steps:
                checkpoint={'adapter':{k:v.cpu() for k,v in get_peft_model_state_dict(model).items()},'optimizer':optimizer.state_dict(),'epoch':epoch+1,'step':step+1,'rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state(),'loss_sum':total,'loss_n':seen}
                temp=folder/'recovery.tmp'
                with temp.open('wb') as f:torch.save(checkpoint,f);f.flush();os.fsync(f.fileno())
                os.replace(temp,folder/'recovery.pt')
        pred=predict(tok,model,val,folder/f'validation_epoch{epoch+1}.jsonl');score=bleu([r['standard'] for r in val],pred)
        record={'epoch':epoch+1,'validation_bleu':score,'train_loss':total/seen,'train_loss_sample_count':seen,'seconds':time.perf_counter()-started};history.append(record);save(folder/'history.json',history);print('VALIDATION',record,flush=True)
        model.save_pretrained(folder/f'epoch{epoch+1}')
        if score>best:best=score;selected=record;save(folder/'selection.json',selected);model.save_pretrained(folder/'best')
    if a.smoke:save(folder/'complete.json',{'smoke':True});return
    chosen_predictions=read(folder/('validation_base.jsonl' if selected['epoch']==0 else f"validation_epoch{selected['epoch']}.jsonl"))
    before={r['sample_id']:r['standard_text'] for r in read(folder/'validation_base.jsonl')};after={r['sample_id']:r['standard_text'] for r in chosen_predictions}
    save(folder/'validation_semantic_review.json',{'automatically_judged':False,'examples':[{'sample_id':r['sample_id'],'category':r['review_category'],'asr_input':r['transcript'],'reference':r['standard'],'base_output':before[r['sample_id']],'selected_output':after[r['sample_id']]} for r in review]})
    from safetensors.torch import load_file
    loaded=set_peft_model_state_dict(model,load_file(str(folder/'best/adapter_model.safetensors')))
    assert not loaded.unexpected_keys
    assert not any('lora_' in k for k in loaded.missing_keys)
    lock=sha(folder/'best/adapter_model.safetensors');save(folder/'selection_lock.json',{'sha256':lock,'selection':selected})
    for split in ['public','hidden']:
        rows=read(ROOT/f'data/basic_translation_test_20261203/{split}_asr.jsonl')
        predict(tok,model,rows,folder/f'{split}_predictions.jsonl')
    assert sha(folder/'best/adapter_model.safetensors')==lock
    save(folder/'complete.json',{'selection':selected,'adapter_sha256':lock,'test_predictions_complete':True})
if __name__=='__main__':main()
