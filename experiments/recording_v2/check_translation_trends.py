import torch
from translation_trends import Model,KINDS
torch.set_num_threads(2);torch.manual_seed(42)
for kind in KINDS:
    model=Model(30,kind).eval();w=128 if kind=='mel_conformer' else 1280
    x=torch.randn(2,24,w);lengths=torch.tensor([17,24]);tgt=torch.tensor([[1,5,7],[1,6,8]]);src=torch.tensor([[1,8,2,0],[1,9,7,2]]) if kind=='audio_text' else None
    y=model(x,lengths,tgt,src)[0];changed=x.clone();changed[0,17:]=100*torch.randn_like(changed[0,17:])
    torch.testing.assert_close(y,model(changed,lengths,tgt,src)[0],atol=3e-5,rtol=3e-5)
    solo=model(x[:1,:17],lengths[:1],tgt[:1],src[:1] if src is not None else None)[0]
    torch.testing.assert_close(y[:1],solo,atol=3e-5,rtol=3e-5)
    future=tgt.clone();future[:,2]=9
    torch.testing.assert_close(y[:,:2],model(x,lengths,future,src)[0][:,:2],atol=3e-5,rtol=3e-5)
    if src is not None:
        empty=torch.zeros_like(src);assert torch.isfinite(model(x,lengths,tgt,empty)[0]).all()
    y.square().mean().backward();assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    print('PASS',kind,'padding, batching, causal decoding, finite gradients')
