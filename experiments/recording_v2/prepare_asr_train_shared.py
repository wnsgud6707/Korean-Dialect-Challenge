"""Resumable Train-only ASR cache. Yield GPU resources to other projects."""
import os
os.environ['OMP_NUM_THREADS']='2'
os.environ['TOKENIZERS_PARALLELISM']='false'
import argparse,json,time,subprocess,gc,wave,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'data/asr_aware_translation_20261204'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return [json.loads(l) for l in p.read_text('utf-8').splitlines() if l.strip()]
def gpu():
    result=subprocess.check_output(['nvidia-smi','--query-gpu=memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True)
    free,util=result.splitlines()[0].split(',');return int(free),int(util)
def main():
    p=argparse.ArgumentParser();p.add_argument('--wait',action='store_true');p.add_argument('--chunk',type=int,default=200);a=p.parse_args()
    OUT.mkdir(exist_ok=True)
    import sys
    sys.path.insert(0,str(ROOT/'scripts'))
    from baseline_data import load_split
    rows,manifest_hash=load_split(ROOT/'data/benchmark_recording_v2','train')
    assert len(rows)==21222
    model_path=ROOT/'data/standardization_models/asr_turbo'
    receipt=json.loads((model_path/'receipt.json').read_text('utf-8'))
    lock={'split':'train','n':len(rows),'manifest_sha256':manifest_hash,'model_revision':receipt['revision'],'model_weights_sha256':sha(model_path/'model.safetensors'),'batch_size':1,'language':'ko','task':'transcribe','max_new_tokens':160,'do_sample':False,'seed':42}
    lp=OUT/'train_asr_lock.json';cache=OUT/'train_asr.jsonl'
    if lp.exists():assert json.loads(lp.read_text('utf-8'))==lock
    else:lp.write_text(json.dumps(lock,indent=2),encoding='utf-8')
    # Recover a torn final write only; never silently discard malformed earlier rows.
    if cache.exists():
        lines=cache.read_bytes().splitlines(keepends=True)
        if lines and not lines[-1].endswith(b'\n'):
            cache.with_suffix('.interrupted').write_bytes(lines[-1]);cache.write_bytes(b''.join(lines[:-1]))
    done=read(cache) if cache.exists() else []
    ids={x['sample_id'] for x in done};assert len(ids)==len(done) and ids<={x['sample_id'] for x in rows}
    todo=[r for r in rows if r['sample_id'] not in ids]
    while todo:
        if (OUT/'STOP').exists():print('STOP requested; cache preserved',flush=True);return
        free,util=gpu()
        status={'state':'waiting_for_gpu','completed':len(rows)-len(todo),'total':len(rows),'gpu_free_mib':free,'gpu_util_percent':util,'start_requires':'free >= 6144 MiB and utilization <= 50%','updated_at':time.time()}
        (OUT/'status.json').write_text(json.dumps(status,indent=2),encoding='utf-8')
        if free<6144 or util>50:
            print('WAIT GPU',free,'MiB free',util,'percent;',status['completed'],'/',len(rows),flush=True)
            if not a.wait:return
            time.sleep(30);continue
        import torch,numpy as np
        from transformers import WhisperProcessor,WhisperForConditionalGeneration
        torch.set_num_threads(2);torch.manual_seed(42);torch.cuda.set_per_process_memory_fraction(.26)
        processor=WhisperProcessor.from_pretrained(model_path,local_files_only=True)
        model=None
        try:
            model=WhisperForConditionalGeneration.from_pretrained(model_path,local_files_only=True,torch_dtype=torch.float16).cuda().eval()
            model.config.forced_decoder_ids=None;model.generation_config.forced_decoder_ids=None
            with cache.open('a',encoding='utf-8') as f:
                for row in todo[:a.chunk]:
                    if (OUT/'STOP').exists() or gpu()[0]<2048:break
                    started=time.perf_counter()
                    with wave.open(row['audio_path'],'rb') as w:
                        assert (w.getframerate(),w.getnchannels(),w.getsampwidth())==(16000,1,2)
                        audio=np.frombuffer(w.readframes(w.getnframes()),dtype='<i2').astype(np.float32)/32768
                    features=processor(audio,sampling_rate=16000,return_tensors='pt',return_attention_mask=True)
                    with torch.inference_mode():
                        output=model.generate(features.input_features.cuda().half(),attention_mask=features.attention_mask.cuda(),language='ko',task='transcribe',max_new_tokens=160,do_sample=False)
                    text=processor.batch_decode(output,skip_special_tokens=True)[0].strip()
                    f.write(json.dumps({'sample_id':row['sample_id'],'transcript':text},ensure_ascii=False)+'\n');f.flush()
                    ids.add(row['sample_id'])
                    del output,features
                    status.update(state='transcribing',completed=len(ids),updated_at=time.time())
                    (OUT/'status.json').write_text(json.dumps(status,indent=2),encoding='utf-8')
                    # Cooperative throttling, not a hard GPU utilization guarantee.
                    time.sleep(max(.1,time.perf_counter()-started))
        except torch.cuda.OutOfMemoryError:
            print('GPU memory pressure; preserving progress and releasing this model',flush=True)
        finally:
            del model,processor;gc.collect();torch.cuda.empty_cache()
        todo=[r for r in rows if r['sample_id'] not in ids]
        print('SAVED',len(ids),'/',len(rows),flush=True)
        if not a.wait and todo:return
        time.sleep(5)
    (OUT/'status.json').write_text(json.dumps({'state':'complete','completed':len(rows),'total':len(rows),'cache_sha256':sha(cache)},indent=2),encoding='utf-8')
    print('TRAIN ASR COMPLETE',flush=True)
if __name__=='__main__':main()
