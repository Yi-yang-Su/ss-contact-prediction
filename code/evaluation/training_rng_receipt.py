"""Sidecar RNG capture at an existing completed-epoch checkpoint boundary.

The frozen trainer and its checkpoint bytes are not changed or reread here.
Pair the sidecar with a stopped checkpoint by run/session/epoch/global_step
before any recovery; this helper alone does not authorize or perform resume.
"""
from pathlib import Path
import datetime,random
import numpy as np
import torch

def capture(trainer=None):
    generators={}
    if trainer is not None:
        for name in ['train_loader','val_loader','test_loader']:
            loader=getattr(trainer,name,None);g=getattr(loader,'generator',None)
            generators[name]=g.get_state().clone() if g is not None else None
    return dict(python=random.getstate(),numpy=np.random.get_state(),torch_cpu=torch.get_rng_state().clone(),
                torch_cuda=[x.clone() for x in torch.cuda.get_rng_state_all()] if torch.cuda.is_initialized() else [],loader_generators=generators)

def restore(state,trainer=None):
    random.setstate(state['python']);np.random.set_state(state['numpy']);torch.set_rng_state(state['torch_cpu'])
    if state['torch_cuda']:
        assert torch.cuda.is_available() and len(state['torch_cuda'])==torch.cuda.device_count()
        torch.cuda.set_rng_state_all(state['torch_cuda'])
    if trainer is not None:
        for name,saved in state['loader_generators'].items():
            loader=getattr(trainer,name,None);g=getattr(loader,'generator',None)
            assert (g is None)==(saved is None)
            if g is not None:g.set_state(saved)

def verify_roundtrip(device='cpu'):
    from types import SimpleNamespace
    device=torch.device(device);g=torch.Generator().manual_seed(12345);trainer=SimpleNamespace(train_loader=SimpleNamespace(generator=g),val_loader=None,test_loader=None)
    torch.manual_seed(934);random.seed(935);np.random.seed(936)
    if device.type=='cuda':torch.cuda.init();torch.cuda.manual_seed_all(937)
    def draw():return (random.random(),np.random.rand(8),torch.rand(8),torch.randperm(13,generator=g),torch.rand(8,device=device))
    state=capture(trainer);expected=draw();draw();restore(state,trainer);observed=draw()
    assert expected[0]==observed[0] and np.array_equal(expected[1],observed[1])
    assert all(torch.equal(a,b) for a,b in zip(expected[2:],observed[2:]))
    return dict(device=str(device),python_numpy_torch_and_loader_roundtrip=True,cuda_states=len(state['torch_cuda']),full_training_trajectory_replay=False)

def install(trainer,destination,bindings):
    destination=Path(destination);original=trainer.save_checkpoint
    def save(*args,**kwargs):
        result=original(*args,**kwargs)
        epoch=kwargs.get('epoch',args[0] if args else None);assert epoch is not None
        record=dict(at=datetime.datetime.now().astimezone().isoformat(),kind='post_save_checkpoint_rng_state',epoch=int(epoch),global_step=int(trainer.global_step),run_id=trainer.run_id,session_id=trainer.session_id,bindings=bindings,torch_version=str(torch.__version__),rng=capture(trainer))
        p=destination/'latest_rng_state.bin';tmp=p.with_suffix('.tmp');torch.save(record,tmp);tmp.replace(p)
        return result
    trainer.save_checkpoint=save
