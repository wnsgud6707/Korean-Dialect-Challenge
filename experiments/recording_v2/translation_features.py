"""Pinned log-Mel and frozen Whisper encoder features. No XLS-R, no labels."""
import argparse,json,wave
import numpy as np
import torch
from xlsr_features import ROOT,read
from baseline_data import load_split,digest
from train_basic_translation import save
OUT=ROOT/'data/translation_features_20261209'
class Store:
    def __init__(self,split,front):
        self.front=front;self.width=128 if front=='mel' else 1280
        self.rows=read(OUT/f'{split}.jsonl');self.index={r['sample_id']:r for r in self.rows}
        complete=json.loads((OUT/f'{split}_complete.json').read_text('utf-8'))
        assert digest(OUT/f'{split}.jsonl')==complete['index_sha256']
        assert len(self.index)==len(self.rows)==complete['n']
        self.data=np.memmap(OUT/f'{split}_{front}.f16',dtype=np.float16,mode='r').reshape(-1,self.width)
    def get(self,sid):
        r=self.index[sid];o,n=r[self.front+'_offset'],r[self.front+'_length']
        return torch.from_numpy(np.array(self.data[o:o+n],dtype=np.float32))
def main():
    p=argparse.ArgumentParser();p.add_argument('--splits',nargs='+',default=['train','validation']);a=p.parse_args()
    torch.set_num_threads(2);torch.manual_seed(42);torch.cuda.set_per_process_memory_fraction(.8)
    from transformers import WhisperFeatureExtractor,WhisperModel
    path=ROOT/'data/standardization_models/asr_turbo';receipt=json.loads((path/'receipt.json').read_text('utf-8'))
    assert digest(path/'model.safetensors')==receipt['files']['model.safetensors']
    feature=WhisperFeatureExtractor.from_pretrained(path,local_files_only=True)
    model=WhisperModel.from_pretrained(path,local_files_only=True,torch_dtype=torch.float16).encoder.cuda().eval()
    OUT.mkdir(exist_ok=True)
    for split in a.splits:
        if (OUT/f'{split}_complete.json').exists():continue
        rows,manifest=load_split(ROOT/'data/benchmark_recording_v2',split)
        lock={'manifest':manifest,'receipt':receipt,'mel':'Whisper log-Mel preprocessing only; no learned weights','batch':2,'encoder_padding_seconds':30,'crop':'ceil(samples/160) Mel, ceil(samples/320) encoder'}
        lp=OUT/f'{split}_lock.json'
        if lp.exists():assert json.loads(lp.read_text('utf-8'))==lock
        else:save(lp,lock)
        idx=OUT/f'{split}.jsonl';done=read(idx) if idx.exists() else []
        assert [r['sample_id'] for r in done]==[r['sample_id'] for r in rows[:len(done)]]
        offsets={f:sum(r[f+'_length'] for r in done) for f in ['mel','whisper']}
        handles={}
        for f,w in [('mel',128),('whisper',1280)]:
            path=OUT/f'{split}_{f}.f16';h=path.open('r+b' if path.exists() else 'w+b');h.truncate(offsets[f]*w*2);h.seek(0,2);handles[f]=h
        with idx.open('a',encoding='utf-8') as log:
            for start in range(len(done),len(rows),2):
                group=rows[start:start+2];arrays=[]
                for r in group:
                    with wave.open(r['audio_path'],'rb') as wav:
                        assert (wav.getframerate(),wav.getnchannels(),wav.getsampwidth())==(16000,1,2)
                        arrays.append(np.frombuffer(wav.readframes(wav.getnframes()),dtype='<i2').astype(np.float32)/32768)
                batch=feature(arrays,sampling_rate=16000,return_tensors='pt').input_features
                with torch.inference_mode():encoded=model(batch.cuda().half()).last_hidden_state.cpu()
                for i,r in enumerate(group):
                    record={'sample_id':r['sample_id']}
                    for f,x,n in [('mel',batch[i].T,(len(arrays[i])+159)//160),('whisper',encoded[i],(len(arrays[i])+319)//320)]:
                        n=min(n,len(x));handles[f].write(x[:n].numpy().astype(np.float16).tobytes());handles[f].flush()
                        record[f+'_offset']=offsets[f];record[f+'_length']=n;offsets[f]+=n
                    log.write(json.dumps(record)+'\n');log.flush()
                if start%200==0:print('FEATURES',split,start+len(group),len(rows),flush=True)
        for h in handles.values():h.close()
        save(OUT/f'{split}_complete.json',{'n':len(rows),'index_sha256':digest(idx),'frames':offsets})
if __name__=='__main__':main()
