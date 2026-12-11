"""Basic character-level GRU-attention / Transformer translation baselines.

Train on frozen Train text pairs. Select by end-to-end Validation corpus BLEU
using the already-frozen Whisper-turbo transcripts. Never opens Test data.
"""
import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path
os.environ.setdefault('OMP_NUM_THREADS', '2')
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence, pad_packed_sequence
from sacrebleu.metrics import BLEU

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'experiments/standardization_v1'))
from text_metrics import normalize
PAD, BOS, EOS, UNK = range(4)

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p): return [json.loads(l) for l in p.read_text('utf-8').splitlines() if l.strip()]
def save(p, obj): p.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')

class Translator(nn.Module):
    def __init__(self, vocab_size, kind, width=192):
        super().__init__()
        self.kind, self.width = kind, width
        self.embedding = nn.Embedding(vocab_size, width, padding_idx=PAD)
        self.dropout = nn.Dropout(.1)
        if kind == 'gru':
            self.encoder = nn.GRU(width, width//2, batch_first=True, bidirectional=True)
            self.decoder = nn.GRU(width, width, batch_first=True)
            self.output = nn.Linear(width*2, vocab_size)
        else:
            self.encoder = nn.TransformerEncoder(nn.TransformerEncoderLayer(width, 4, width*4, .1, batch_first=True), 2, enable_nested_tensor=False)
            self.decoder = nn.TransformerDecoder(nn.TransformerDecoderLayer(width, 4, width*4, .1, batch_first=True), 2)
            self.output = nn.Linear(width, vocab_size)
            position = torch.arange(4096).unsqueeze(1)
            frequency = torch.exp(torch.arange(0,width,2)*(-math.log(10000)/width))
            pe = torch.zeros(4096,width)
            pe[:,0::2], pe[:,1::2] = torch.sin(position*frequency), torch.cos(position*frequency)
            self.register_buffer('position', pe)
            # Keep token embeddings and sinusoidal positions on comparable scales.
            # This is the usual small uniform initialization, not a pretrained model.
            nn.init.uniform_(self.embedding.weight, -.1, .1)
            with torch.no_grad(): self.embedding.weight[PAD].zero_()

    def embed(self, x):
        e = self.embedding(x)
        if self.kind != 'gru': e = e*math.sqrt(self.width) + self.position[:x.shape[1]]
        return self.dropout(e)

    def encode(self, src):
        mask = src.eq(PAD)
        if self.kind == 'gru':
            packed = pack_padded_sequence(self.embed(src), (~mask).sum(1).cpu(), batch_first=True, enforce_sorted=False)
            memory, state = self.encoder(packed)
            memory, _ = pad_packed_sequence(memory, batch_first=True, total_length=src.shape[1])
            state = torch.cat([state[0], state[1]], dim=-1).unsqueeze(0)
        else:
            memory = self.encoder(self.embed(src), src_key_padding_mask=mask)
            state = None
        return memory, mask, state

    def decode(self, tgt, memory, mask, state):
        if self.kind == 'gru':
            hidden, state = self.decoder(self.embed(tgt), state)
            attention = (hidden @ memory.transpose(1,2))/math.sqrt(self.width)
            attention = attention.masked_fill(mask.unsqueeze(1), float('-inf')).softmax(-1)
            return self.output(torch.cat([hidden, attention @ memory], -1)), state
        causal = torch.ones(tgt.shape[1], tgt.shape[1], dtype=torch.bool, device=tgt.device).triu(1)
        hidden = self.decoder(self.embed(tgt), memory, tgt_mask=causal, tgt_key_padding_mask=tgt.eq(PAD), memory_key_padding_mask=mask)
        return self.output(hidden), None

    def forward(self, src, tgt):
        return self.decode(tgt, *self.encode(src))[0]

    @torch.inference_mode()
    def generate(self, src, limit=128):
        memory, mask, state = self.encode(src)
        generated = torch.full((len(src),1), BOS, device=src.device, dtype=torch.long)
        done = torch.zeros(len(src), device=src.device, dtype=torch.bool)
        for _ in range(limit):
            token_input = generated[:,-1:] if self.kind == 'gru' else generated
            logits, state = self.decode(token_input, memory, mask, state)
            logits[:,-1,PAD] = logits[:,-1,BOS] = float('-inf')
            nxt = logits[:,-1].argmax(-1).masked_fill(done, EOS)
            generated = torch.cat([generated, nxt[:,None]], 1)
            done |= nxt.eq(EOS)
            if done.all(): break
        return generated[:,1:].cpu().tolist()

def encode(text, vocab): return [BOS]+[vocab.get(c, UNK) for c in normalize(text)]+[EOS]
def tensor_batch(texts, vocab, device):
    return pad_sequence([torch.tensor(encode(x,vocab)) for x in texts],batch_first=True,padding_value=PAD).to(device)
def decode(ids, chars):
    if EOS in ids: ids=ids[:ids.index(EOS)]
    return ''.join(chars[i] if i>=4 else '\ufffd' if i==UNK else '' for i in ids)
def bleu(refs, hyps):
    return BLEU(tokenize='none',smooth_method='exp',effective_order=False).corpus_score([normalize(x) for x in hyps],[[normalize(x) for x in refs]]).score

def predict(model, texts, vocab, chars, device, batch_size=64, step_sleep=0):
    model.eval()
    results=[]
    for start in range(0,len(texts),batch_size):
        results.extend(decode(x,chars) for x in model.generate(tensor_batch(texts[start:start+batch_size],vocab,device)))
        if step_sleep: time.sleep(step_sleep)
    return results

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--model',choices=['gru','transformer'],required=True)
    parser.add_argument('--epochs',type=int,default=10)
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--run-suffix',default='')
    parser.add_argument('--train-asr',type=Path)
    parser.add_argument('--batch-size',type=int,default=128)
    parser.add_argument('--prediction-batch-size',type=int,default=64)
    parser.add_argument('--gpu-fraction',type=float,default=.45)
    parser.add_argument('--step-sleep',type=float,default=0)
    args=parser.parse_args()
    torch.set_num_threads(2);random.seed(42);torch.manual_seed(42)
    torch.backends.cudnn.benchmark=False
    if torch.cuda.is_available():torch.cuda.set_per_process_memory_fraction(args.gpu_fraction)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    base=ROOT/'data/expansion_v2/selection'
    lock=json.loads((base/'report.json').read_text('utf-8'))
    for s in ('train','validation'): assert sha(base/f'{s}.jsonl')==lock['manifests'][s]
    train,val=read(base/'train.jsonl'),read(base/'validation.jsonl')
    train_asr_hash=None
    if args.train_asr:
        cached=read(args.train_asr);by_id={r['sample_id']:r['transcript'] for r in cached}
        assert len(cached)==len(by_id)==len(train) and set(by_id)=={r['sample_id'] for r in train}
        train_asr_hash=sha(args.train_asr)
        train=[dict(r,dialect=by_id[r['sample_id']]) for r in train]
    assert not {r['sample_id'] for r in train}&{r['sample_id'] for r in val}
    recording=lambda r:(r['datasetkey'],r['recording_id'])
    assert not {recording(r) for r in train}&{recording(r) for r in val}
    asr_path=ROOT/'data/standardization_recording_v2/asr_turbo_validation.jsonl'
    asr={r['sample_id']:r['transcript'] for r in read(asr_path)}
    assert set(asr)=={r['sample_id'] for r in val}
    chars=['<pad>','<bos>','<eos>','<unk>']+sorted(set(''.join(normalize(r[k]) for r in train for k in ('dialect','standard'))))
    vocab={c:i for i,c in enumerate(chars)}
    if args.run_suffix and not args.run_suffix.replace('_','').isalnum(): raise ValueError('Invalid run suffix')
    out=ROOT/f'artifacts/basic_translation_20261202/{args.model}{"_smoke" if args.smoke else ""}{args.run_suffix}'
    out.mkdir(parents=True,exist_ok=False)
    (out/'training_source.py').write_text(Path(__file__).read_text('utf-8'),encoding='utf-8')
    if args.smoke:train,val=train[:128],val[:16]
    config=dict(model=args.model,width=192,epochs=args.epochs,seed=42,batch_size=args.batch_size,lr=.001 if args.model=='gru' else .0003,
                train_input='cached Whisper ASR' if args.train_asr else 'gold dialect',train_asr_sha256=train_asr_hash,
                prediction_batch_size=args.prediction_batch_size,gpu_fraction=args.gpu_fraction,step_sleep=args.step_sleep,
                transformer_embedding_init='uniform(-0.1,0.1), padding zero',generation_limit=128,dropout=.1,
                training='from scratch; teacher forcing; character vocabulary from Train only',selection='full validation speech-input corpus BLEU',
                train_n=len(train),validation_n=len(val),manifest_hashes={s:lock['manifests'][s] for s in ('train','validation')},
                asr_sha256=sha(asr_path),device=device,torch_version=torch.__version__,smoke=args.smoke)
    save(out/'config.json',config);save(out/'vocab.json',chars)
    model=Translator(len(chars),args.model).to(device)
    config['parameters']=sum(p.numel() for p in model.parameters());save(out/'config.json',config)
    optimizer=torch.optim.AdamW(model.parameters(),lr=config['lr'],weight_decay=.01)
    history=[];best=-1.;started=time.perf_counter()
    refs=[r['standard'] for r in val]
    val_inputs=[asr[r['sample_id']] for r in val]
    save(out/'controls.json',{'asr_only_bleu':bleu(refs,val_inputs),'gold_dialect_copy_bleu':bleu(refs,[r['dialect'] for r in val])})
    for epoch in range(args.epochs):
        model.train();order=list(train);random.Random(42+epoch).shuffle(order);total=0.;count=0
        for offset in range(0,len(order),args.batch_size):
            rows=order[offset:offset+args.batch_size]
            src=tensor_batch([r['dialect'] for r in rows],vocab,device)
            tgt=tensor_batch([r['standard'] for r in rows],vocab,device)
            optimizer.zero_grad(set_to_none=True)
            logits=model(src,tgt[:,:-1])
            loss=nn.functional.cross_entropy(logits.reshape(-1,len(chars)),tgt[:,1:].reshape(-1),ignore_index=PAD)
            if not torch.isfinite(loss): raise ValueError('Nonfinite loss')
            loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step()
            n=int(tgt[:,1:].ne(PAD).sum());total+=loss.item()*n;count+=n
            if args.step_sleep:time.sleep(args.step_sleep)
        outputs=predict(model,val_inputs,vocab,chars,device,args.prediction_batch_size,args.step_sleep)
        metric=bleu(refs,outputs)
        record=dict(epoch=epoch+1,train_token_loss=total/count,validation_speech_bleu=metric,elapsed_seconds=time.perf_counter()-started)
        history.append(record);save(out/'history.json',history);print(json.dumps(record),flush=True)
        if metric>best:
            best=metric
            torch.save(model.state_dict(),out/'best.pt')
            save(out/'selection.json',record)
            (out/'validation_predictions.jsonl').write_text(''.join(json.dumps(dict(sample_id=r['sample_id'],standard_text=t),ensure_ascii=False)+'\n' for r,t in zip(val,outputs)),encoding='utf-8')
        torch.save(dict(model=model.state_dict(),optimizer=optimizer.state_dict(),epoch=epoch+1),out/'last.pt')
    model.load_state_dict(torch.load(out/'best.pt',map_location=device,weights_only=True))
    oracle=predict(model,[r['dialect'] for r in val],vocab,chars,device,args.prediction_batch_size,args.step_sleep)
    save(out/'final_validation.json',dict(best_speech_bleu=best,gold_transcript_bleu=bleu(refs,oracle),test_used=False,seconds=time.perf_counter()-started))
    print('DONE',args.model,best,flush=True)

if __name__=='__main__':main()
