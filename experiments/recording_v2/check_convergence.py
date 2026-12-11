"""Check stopping semantics and compatibility with all small-model snapshots."""
import json
import torch
from train_convergence import REGISTRY,ROOT,should_stop
from train_basic_translation import Translator
from train_copy_translation import CopyTranslator
from xlsr_baselines import CTC,SpeechDecoder
from conformer_models import build
from translation_trends import Model

def main():
    torch.set_num_threads(2)
    curve=lambda xs:[{'score':x} for x in xs]
    assert not should_stop(curve([10]+[9]*7),.05)
    assert should_stop(curve([10]+[9]*8),.05)
    assert not should_stop(curve([10+i*.1 for i in range(100)]),.05)
    assert not should_stop(curve([10]+[9]*7+[10.1]),.05)
    # Tiny numerical improvements do not reset the patience indefinitely.
    assert should_stop(curve([10]+[10+i*.001 for i in range(1,9)]),.05)
    count=0
    for key,(family,source) in REGISTRY.items():
        if family not in ('text','xlsr','trends'):continue
        path=ROOT/source;vp=path/'vocab.json'
        if not vp.exists():vp=path.parent/'vocab.json'
        n=len(json.loads(vp.read_text('utf-8')))
        if family=='text':model=CopyTranslator(n) if key=='copy_transformer' else Translator(n,'gru' if key=='gru' else 'transformer')
        elif family=='xlsr':
            kind='ctc' if key.endswith('ctc') else 'direct'
            model=build(kind,n) if key.startswith('conformer') else CTC(n) if kind=='ctc' else SpeechDecoder(n)
        else:model=Model(n,key.removeprefix('trends_'))
        model.load_state_dict(torch.load(path/'best.pt',map_location='cpu',weights_only=True));count+=1
        del model
    assert count==13
    print('PASS: plateau, patience reset, rising curve, and 13 checkpoint architectures')

if __name__=='__main__':main()
