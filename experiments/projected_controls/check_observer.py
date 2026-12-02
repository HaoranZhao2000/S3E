"""CPU tests of observer transparency and actual-delta first-order prediction."""
import sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).parent))
from run import observed_forward, gradient
sys.path.insert(0,sys.argv[1]+'/scripts'); sys.path.insert(0,sys.argv[1])
import run_s3e_e5_layer_direction_intervention as base
from types import SimpleNamespace
class Toy(torch.nn.Module):
    def __init__(self,dtype):
        super().__init__(); self.layer=torch.nn.Identity(); self.dtype=dtype
        self.weight=torch.tensor([[.3,-.2,.7,.1],[-.6,.3,.2,.4]],dtype=dtype)
    def forward(self,**kw):
        h=self.layer(torch.tensor([[[1.3,.7,-.8,2.4]]],dtype=self.dtype))
        return SimpleNamespace(logits=h@self.weight.T)
base.find_transformer_layers=lambda m:[m.layer]
base.module_index_for_layer=lambda *_:0
base.prepare_model_inputs=lambda *_:{}
for dtype in [torch.float32,torch.bfloat16]:
    wrapper=SimpleNamespace(_model=Toy(dtype))
    v=np.array([1,2,3,4],np.float32); v/=np.linalg.norm(v)
    q=np.array([2,-1,4,.5],np.float32); q/=np.linalg.norm(q)
    baseline,g,h=gradient(base,wrapper,None,'',0,0,1,1)
    for ref in [None,q]:
        for alpha in [0,.25,.5,.75,1]:
            logits,audit,before,after=observed_forward(base,wrapper,None,'',0,v,alpha,.2,ref,-.3)
            original,_=base.forward_logits_with_optional_intervention(wrapper,None,'',layer_id=0,direction=v,alpha=alpha,projection_offset=.2,energy_match_reference_direction=ref,energy_match_reference_projection_offset=-.3,preserve_residual_norm=True)
            assert np.array_equal(logits,original['logits'])
            assert np.array_equal(before,h)
            if alpha==0: assert np.array_equal(before,after)
            if dtype==torch.float32:
                damage=baseline-float(logits[0]-logits[1]); prediction=float(g@(before-after))
                assert abs(damage-prediction)<1e-6,(damage,prediction)
            assert len(wrapper._model._forward_pre_hooks)==0
            assert len(wrapper._model.layer._forward_hooks)==0
print('PASS: 20 original-forward equivalence cases, FP32 linear first-order exactness, BF16 actual deltas, alpha=0 identity, hook cleanup')
