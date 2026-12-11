"""Pinned, frozen XLS-R frame features; resumable local cache, no text inputs."""
import argparse,json,sys,wave,time
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts'))
from baseline_data import load_split,digest
OUT=ROOT/'data/xlsr_features_20261206'
def read(p):return [json.loads(x) for x in p.read_text('utf-8').splitlines() if x.strip()]
class Features:
    def __init__(self,split):
        self.rows=read(OUT/f'{split}.jsonl');self.index={r['sample_id']:r for r in self.rows}
        assert len(self.index)==len(self.rows)
        self.data=np.memmap(OUT/f'{split}.f16',mode='r',dtype=np.float16).reshape(-1,1024)
    def get(self,sid):
        r=self.index[sid]
        return torch.from_numpy(np.array(self.data[r['offset']:r['offset']+r['length']],dtype=np.float32))
def main():
    p=argparse.ArgumentParser();p.add_argument('--splits',nargs='+',default=['train','validation']);args=p.parse_args()
    torch.set_num_threads(2);torch.manual_seed(42)
    if torch.cuda.is_available():torch.cuda.set_per_process_memory_fraction(.8)
    device='cuda' if torch.cuda.is_available() else 'cpu';dtype=torch.float16 if device=='cuda' else torch.float32
    from transformers import Wav2Vec2Model,AutoFeatureExtractor
    folder=ROOT/'data/standardization_models/xlsr';receipt=json.loads((folder/'receipt.json').read_text('utf-8'))
    assert digest(folder/'pytorch_model.bin')==receipt['files']['pytorch_model.bin']
    extractor=AutoFeatureExtractor.from_pretrained(folder,local_files_only=True)
    model=Wav2Vec2Model.from_pretrained(folder,local_files_only=True,torch_dtype=dtype).to(device).eval()
    OUT.mkdir(exist_ok=True)
    for split in args.splits:
        rows,source=load_split(ROOT/'data/benchmark_recording_v2',split)
        meta={'split':split,'n':len(rows),'manifest_sha256':source,'encoder':receipt,'width':1024,'dtype':'float16','frozen':True,'batch':4}
        mp=OUT/f'{split}_lock.json'
        if mp.exists():assert json.loads(mp.read_text('utf-8'))==meta
        else:mp.write_text(json.dumps(meta,indent=2),encoding='utf-8')
        idx=OUT/f'{split}.jsonl';binary=OUT/f'{split}.f16'
        done=read(idx) if idx.exists() else []
        assert [r['sample_id'] for r in done]==[r['sample_id'] for r in rows[:len(done)]]
        offset=sum(r['length'] for r in done)
        with binary.open('r+b' if binary.exists() else 'w+b') as f,idx.open('a',encoding='utf-8') as g:
            f.truncate(offset*1024*2);f.seek(0,2)
            for start in range(len(done),len(rows),4):
                batch=rows[start:start+4];arrays=[]
                for row in batch:
                    with wave.open(row['audio_path'],'rb') as w:
                        assert (w.getframerate(),w.getnchannels(),w.getsampwidth())==(16000,1,2)
                        arrays.append(np.frombuffer(w.readframes(w.getnframes()),dtype='<i2').astype(np.float32)/32768)
                inputs=extractor(arrays,sampling_rate=16000,padding=True,return_attention_mask=True,return_tensors='pt')
                lengths=model._get_feat_extract_output_lengths(inputs['attention_mask'].sum(1)).tolist()
                with torch.inference_mode():hidden=model(input_values=inputs['input_values'].to(device,dtype=dtype),attention_mask=inputs['attention_mask'].to(device)).last_hidden_state.cpu()
                for row,feature,length in zip(batch,hidden,lengths):
                    f.write(feature[:length].numpy().astype(np.float16).tobytes());f.flush()
                    g.write(json.dumps({'sample_id':row['sample_id'],'offset':offset,'length':length})+'\n');g.flush();offset+=length
                if start%200==0:print('XLSR FEATURES',split,start+len(batch),len(rows),flush=True)
        (OUT/f'{split}_complete.json').write_text(json.dumps({'n':len(rows),'frames':offset,'index_sha256':digest(idx),'bytes':binary.stat().st_size},indent=2),encoding='utf-8')
    print('DONE FEATURES',flush=True)
if __name__=='__main__':main()
