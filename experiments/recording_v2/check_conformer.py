import torch
from conformer_models import build
torch.set_num_threads(2);torch.manual_seed(42)
for kind in ('ctc','direct'):
    model=build(kind,32).eval()
    x=torch.randn(2,20,1024);lengths=torch.tensor([13,20]);target=torch.tensor([[1,5,6],[1,7,8]])
    def forward(x):return model(x,lengths) if kind=='ctc' else model(x,lengths,target)
    y=forward(x);changed=x.clone();changed[0,13:]=torch.randn_like(changed[0,13:])*100
    z=forward(changed)
    torch.testing.assert_close(y[0,:13] if kind=='ctc' else y[0],z[0,:13] if kind=='ctc' else z[0],atol=2e-5,rtol=2e-5)
    solo=model(x[:1,:13],lengths[:1]) if kind=='ctc' else model(x[:1,:13],lengths[:1],target[:1])
    torch.testing.assert_close(y[0,:13] if kind=='ctc' else y[0],solo[0],atol=2e-5,rtol=2e-5)
    if kind=='direct':
        future=target.clone();future[:,2]=9
        torch.testing.assert_close(y[:,:2],model(x,lengths,future)[:,:2],atol=2e-5,rtol=2e-5)
    y.square().mean().backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    assert any(p.grad is not None and p.grad.abs().sum()>0 for n,p in model.named_parameters() if '.depth.' in n)
    print('PASS',kind,'padding, batch invariance, causal decoder, finite convolution gradients')
