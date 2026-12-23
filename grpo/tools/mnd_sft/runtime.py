"""Explicit local checkpoint loading and frame-accurate codec preparation."""
import hashlib
from pathlib import Path
import math
import torch


def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(8<<20),b''):
            h.update(block)
    return h.hexdigest()


def identities(root):
    return {str(p.relative_to(root)):digest(p) for p in
            [root/'ckpt/model.safetensors',root/'ckpt/_upstream/config.json',root/'ckpt/_upstream/tokenizer.model',root/'ckpt/_upstream/mimi.safetensors']}


def load(root, device, dtype=torch.bfloat16):
    from moshi.models import loaders
    from moshi.run_inference import get_condition_tensors
    ci=loaders.CheckpointInfo.from_hf_repo('kyutai/hibiki-zero-3b-pytorch-bf16',str(root/'ckpt/model.safetensors'),str(root/'ckpt/_upstream/mimi.safetensors'),str(root/'ckpt/_upstream/tokenizer.model'),lora_weights=None,config_path=str(root/'ckpt/_upstream/config.json'),revision=None)
    mimi=ci.get_mimi(device=device)
    lm=ci.get_moshi(device=device,dtype=dtype,fuse_lora=True).eval()
    tok=ci.get_text_tokenizer()
    conditions=get_condition_tensors(ci.model_type,lm,batch_size=1,cfg_coef=1)
    if mimi.frame_rate!=12.5 or mimi.sample_rate % mimi.frame_rate:
        raise ValueError('expected exact 12.5 Hz codec frames')
    return ci,mimi,lm,tok,conditions


@torch.no_grad()
def user_codes(mimi, path, frames, warm_frames, device):
    import sphn
    from hibiki_zero.inference import add_input_eos
    wav,sr=sphn.read(str(path))
    if sr!=mimi.sample_rate:
        wav=sphn.resample(wav,sr,mimi.sample_rate)
    wav=torch.as_tensor(wav).float()
    if wav.ndim==2:
        wav=wav.mean(0)
    fs=int(mimi.sample_rate/mimi.frame_rate)
    duration=wav.numel()/mimi.sample_rate
    if frames*fs < wav.numel():
        raise ValueError('audio would be truncated')
    padded=torch.zeros(1,1,frames*fs,device=device)
    padded[0,0,:wav.numel()]=wav.to(device)
    codes=add_input_eos(mimi.encode(padded),mimi,[duration])
    warm=mimi.encode(torch.zeros(1,1,fs*warm_frames,device=device))
    if codes.shape[-1]!=frames or warm.shape[-1]!=warm_frames:
        raise ValueError('codec frame count differs from requested schedule')
    result=torch.cat([warm,codes],-1)
    assert_input_identity(result,result,mimi.cardinality)
    return result


def assert_input_identity(training, decoding, marker_id):
    """Require exact full input and one complete all-codebook EOS frame."""
    for codes in (training, decoding):
        if codes.ndim!=3 or codes.shape[0]!=1:
            raise ValueError('single row input required')
        marked=codes.eq(marker_id)
        positions=marked.any(1)[0].nonzero().flatten()
        if len(positions)!=1 or not bool(marked[...,int(positions[0])].all()):
            raise ValueError('exactly one all-codebook marker frame required')
    if training.shape!=decoding.shape or not torch.equal(training,decoding):
        raise ValueError('training/scoring input differs from decoding path')
    return {'bit_identical':True,'marker_raw_frame':int(positions[0]),
            'all_codebooks':True,'marker_frames':1}


@torch.no_grad()
def checked_user_codes(mimi,path,frames,warm_frames,device,decode_frames):
    training=user_codes(mimi,path,frames,warm_frames,device)
    decoding=user_codes(mimi,path,decode_frames,warm_frames,device)
    receipt=assert_input_identity(training,decoding,mimi.cardinality)
    return training,receipt
