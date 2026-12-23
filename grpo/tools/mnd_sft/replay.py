"""V-K1: capture own greedy/PAD-2 stream and independently teacher-force it.

Invocation is explicit; GPU execution belongs to the GPU claim holder.
python -m tools.mnd_sft.replay --root M --out NEW_DIRECTORY
"""
import argparse
import json
import math
from pathlib import Path
import torch
from .core import temporal_inputs, selected_logp, check_logp
from .targets import eos_observation
from .gate_policy import POLICY, numerical
from .replay_ids import select_ids
from .input_controls import evaluate as input_controls
from .runtime import identities, digest
from .diagnostics import compare, fp32_head_logp, nll_comparison, independent_ce_nll, alignment_controls


class Eager:
    def __init__(self, fn, **kwargs):
        self.fn = fn
    def __call__(self, *args, **kwargs):
        return self.fn(*args, **kwargs)


def capture(lm, gen_class, config, conditions, user, pad, penalty=2., diagnostics=None):
    """Capture raw clock including warmup. Disable CUDA graphs to observe every step."""
    import moshi.models.lm as lm_module
    original_graph = lm_module.CUDAGraphed
    original_text, original_depth = lm.forward_text, lm.forward_depformer
    inputs, text_logits, audio_logp, text_ids, audio_ids = [], [], [], [], []

    def forward_text(sequence, *args):
        inputs.append(sequence.detach().cpu().clone())
        result=original_text(sequence, *args)
        if diagnostics is not None:
            diagnostics.setdefault("hidden",[]).append(result[0].detach().cpu())
        return result

    def hook(logits):
        text_logits.append(logits.detach().float().cpu().clone())
        logits[..., pad] -= penalty

    def forward_depth(index, prev, hidden):
        logits = original_depth(index, prev, hidden)
        chosen = logits.argmax(-1)
        audio_logp.append(selected_logp(logits, chosen).detach().cpu())
        return logits

    try:
        lm_module.CUDAGraphed = Eager
        lm.forward_text, lm.forward_depformer = forward_text, forward_depth
        settings = dict(config)
        settings.update(use_sampling=False, cfg_coef=1,
                        on_text_logits_hook=hook,
                        on_text_hook=lambda x: text_ids.append(x.detach().cpu().clone()),
                        on_audio_hook=lambda x: audio_ids.append(x.detach().cpu().clone()))
        gen = gen_class(lm, condition_tensors=conditions, **settings)
        with gen.streaming(1):
            for s in range(user.shape[-1]):
                gen.step(user[..., s:s+1])
        generated = torch.cat([torch.stack(text_ids, -1).unsqueeze(1), torch.stack(audio_ids, -1)], 1)
        expected_text = torch.cat(text_logits, 2)
        expected_audio_logp = torch.cat(audio_logp, 1).reshape(1, user.shape[-1], lm.dep_q).transpose(1,2)
        return generated, torch.cat(inputs, -1), expected_text, expected_audio_logp
    finally:
        lm_module.CUDAGraphed = original_graph
        lm.forward_text, lm.forward_depformer = original_text, original_depth


@torch.no_grad()
def verify(lm, generated, user, captured, expected_text, expected_audio_logp, conditions, pad, atol, streaming_hidden=None, eos=None):
    inputs = temporal_inputs(lm._get_initial_token().cpu(), lm.delays, generated, user.cpu())
    reconstruction_exact=torch.equal(inputs,captured)
    summed = lm.fuser.get_sum(conditions) if lm.fuser else None
    cross = lm.fuser.get_cross(conditions) if lm.fuser else None
    hidden, logits = lm.forward_text(inputs.to(lm.device), summed, cross)
    target = generated[:, :1]
    if hidden.dtype!=lm.text_linear.weight.dtype or logits.dtype!=lm.text_linear.weight.dtype:
        raise ValueError('teacher activations differ from LM weight dtype')
    teacher_logp=selected_logp(logits.cpu(),target)
    live_logp=selected_logp(expected_text,target)
    nll={"teacher_vs_live":nll_comparison(teacher_logp,live_logp,scope="own generated targets including warmup, teacher-forced versus streaming (runtime dtype in precision receipt); not golden step-0 training"),
         "same_logits_fp32_ce":independent_ce_nll(logits,target,teacher_logp)}
    raw = compare(teacher_logp, live_logp, atol, targets=target,pad=pad,max_delay=max(lm.delays))
    adjusted = logits.cpu().float().clone()
    expected_adjusted = expected_text.clone()
    adjusted[...,pad] -= 2.
    expected_adjusted[...,pad] -= 2.
    penalized = compare(selected_logp(adjusted,target), selected_logp(expected_adjusted,target), atol,targets=target,pad=pad,max_delay=max(lm.delays))
    # Depformer consumes the CURRENT text and preceding audio codebooks.
    sequence = torch.cat([generated, torch.zeros_like(user.cpu())],1).to(lm.device)
    audio = lm.forward_depformer_training(sequence, hidden)
    audio_result = compare(selected_logp(audio.cpu(),generated[:,1:]), expected_audio_logp, atol,max_delay=max(lm.delays))
    head={"status":"NOT_REQUESTED"}
    if streaming_hidden is not None:
        try:
            teacher_fp32=fp32_head_logp(lm,hidden,target)
            live_fp32=fp32_head_logp(lm,streaming_hidden,target)
            nll["teacher_bf16_vs_fp32_head"]=nll_comparison(teacher_logp,teacher_fp32,scope="same teacher-forced hidden states, bf16 versus fp32 output projection; not independent fp32 trunk")
            nll["teacher_vs_live_fp32_heads"]=nll_comparison(teacher_fp32,live_fp32,scope="teacher-forced versus streaming hidden states projected in fp32")
            head=compare(teacher_fp32,live_fp32,atol,targets=target,pad=pad,max_delay=max(lm.delays))
            head["scope"]="fp32 text output projection and softmax only; temporal trunk dtype unchanged"
        except torch.OutOfMemoryError:
            head={"status":"SKIPPED_OOM","scope":"fp32 text head only"}
            if lm.device.type=="cuda": torch.cuda.empty_cache()
    negative=alignment_controls(logits,target.to(logits.device),pad=pad,eos=eos,atol=atol) if eos is not None else {'status':'NOT_REQUESTED'}
    return {'alignment_controls':negative,'status':'PASS' if (eos is None or negative['status']=='PASS') and reconstruction_exact and all(x['status']=='PASS' for x in (raw,penalized,audio_result)) else 'FAIL',
            'nll_diagnostics':nll,'text_raw':raw, 'text_pad2':penalized, 'audio':audio_result,'fp32_head':head,
            'input_reconstruction_exact':reconstruction_exact, 'includes_silent_warmup':True}


def main():
    from moshi.models import LMGen, loaders
    from moshi.run_inference import get_condition_tensors
    from hibiki_zero.inference import add_input_eos
    import sphn
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--device',default='cuda')
    p.add_argument('--dtype',choices=['bfloat16','float32'],default='bfloat16')
    p.add_argument('--clips',type=int,default=5,help='Full-fp32 diagnostic accepts one or two clips; bf16 requires five')
    p.add_argument('--clip-ids',nargs='+',help='Explicit ordered clip IDs; count must match --clips')
    p.add_argument('--text-gate-only',action='store_true',help='Explicit two-clip fp32 TEXT gate; input controls run as next stage')
    p.add_argument('--seed',type=int,default=1773)
    p.add_argument('--atol',type=float,default=.05,help='Predeclared max abs per-token logp error; do not tune after seeing failures')
    args=p.parse_args()
    if args.atol <= 0:
        p.error('atol must be positive')
    if (args.dtype=='float32' and args.clips not in (1,2)) or (args.dtype=='bfloat16' and args.clips!=5):
        p.error('float32 requires --clips 1 or 2; bfloat16 requires five')
    if args.text_gate_only and (args.dtype!='float32' or args.clips!=2 or not args.clip_ids or args.atol!=.05):
        p.error('TEXT gate requires two explicit float32 clips at .05')
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.set_float32_matmul_precision('highest')
    root=args.root
    args.out.mkdir(parents=True,exist_ok=False)
    ids=select_ids(root/'golden/pilot.txt',args.clips,args.clip_ids)
    manifest={r['id']:r for line in (root/'data200/manifest.jsonl').open() if (r:=json.loads(line))['id'] in ids}
    if set(manifest)!=set(ids):
        raise ValueError('requested replay IDs missing from Hindi manifest')
    ci=loaders.CheckpointInfo.from_hf_repo('kyutai/hibiki-zero-3b-pytorch-bf16',str(root/'ckpt/model.safetensors'),str(root/'ckpt/_upstream/mimi.safetensors'),str(root/'ckpt/_upstream/tokenizer.model'),lora_weights=None,config_path=str(root/'ckpt/_upstream/config.json'),revision=None)
    mimi=ci.get_mimi(device=args.device)
    lm=ci.get_moshi(device=args.device,dtype=getattr(torch,args.dtype),fuse_lora=True).eval()
    if any(p.is_floating_point() and p.dtype!=getattr(torch,args.dtype) for p in lm.parameters()):
        raise ValueError('LM floating weights differ from requested dtype')
    tok=ci.get_text_tokenizer()
    conditions=get_condition_tensors(ci.model_type,lm,batch_size=1,cfg_coef=1)
    if mimi.frame_rate != 12.5:
        raise ValueError(f'frame rate differs: {mimi.frame_rate}')
    frame=int(mimi.sample_rate/mimi.frame_rate)
    config=dict(ci.lm_gen_config)
    max_delay=max(lm.delays)
    identity=identities(root)
    rows=[]
    eos_profiles=[]
    if args.device.startswith('cuda'):
        torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        warm=mimi.encode(torch.zeros(1,1,frame*max_delay,device=args.device))
        for clip in ids:
            wav,sr=sphn.read(str(root/'data200'/manifest[clip]['audio']))
            if sr != mimi.sample_rate:
                wav=sphn.resample(wav,sr,mimi.sample_rate)
            wav=torch.as_tensor(wav).float()
            if wav.ndim==2:
                wav=wav.mean(0)
            duration=wav.numel()/mimi.sample_rate
            n=math.ceil((duration+10)*mimi.frame_rate)*frame
            padded=torch.zeros(1,1,n,device=args.device)
            padded[0,0,:wav.numel()]=wav.to(args.device)
            unmarked=mimi.encode(padded)
            encoded=add_input_eos(unmarked,mimi,[duration])
            user=torch.cat([warm,encoded],-1)
            torch.manual_seed(args.seed)
            trace={}
            generated,inputs,text,audio=capture(lm,LMGen,config,conditions,user,tok.pad_id(),diagnostics=trace)
            streaming_hidden=torch.cat(trace.pop('hidden'),1)
            metrics=verify(lm,generated,user,inputs,text,audio,conditions,tok.pad_id(),args.atol,streaming_hidden,eos=tok.eos_id())
            metrics['input_alignment_controls']={'status':'NOT_RUN'} if args.text_gate_only else input_controls(lm,generated,user,torch.cat([warm,unmarked],-1),mimi.cardinality,conditions,tok.pad_id())
            if metrics['input_alignment_controls']['status']!='PASS':
                metrics['status']='FAIL'
            metrics['precision']={'weights':args.dtype,'streaming_hidden':str(streaming_hidden.dtype),'tf32':False,'autocast':torch.is_autocast_enabled()}
            if streaming_hidden.dtype!=getattr(torch,args.dtype):
                raise ValueError('streaming activations differ from requested dtype')
            del streaming_hidden
            torch.manual_seed(args.seed)
            repeated,repeated_inputs,repeated_text,repeated_audio=capture(lm,LMGen,config,conditions,user,tok.pad_id())
            repeat={'text':compare(selected_logp(repeated_text,generated[:,:1]),selected_logp(text,generated[:,:1]),args.atol,targets=generated[:,:1],pad=tok.pad_id(),max_delay=max_delay),
                    'generated_token_disagreements':int((generated!=repeated).sum()),
                    'inputs_exact':torch.equal(inputs,repeated_inputs),'seed':args.seed}
            repeat['audio']=compare(repeated_audio,audio,args.atol,max_delay=max_delay) if torch.equal(generated,repeated) else {'status':'NOT_COMPARABLE_TOKEN_DIVERGENCE'}
            repeat['interpretation']='Same-seed live/live diagnostic; divergent histories are not a fixed-history numerical noise floor'
            metrics['live_repeat_control']=repeat
            if repeat['generated_token_disagreements'] or not repeat['inputs_exact'] or repeat['text']['status']!='PASS' or repeat['audio']['status']!='PASS':
                metrics['status']='FAIL'
            del repeated,repeated_inputs,repeated_text,repeated_audio
            torch.save({'clip_id':clip,'identities':identity,'generated_raw_clock':generated,'user_raw_clock':user.cpu(),'unmarked_raw_clock':torch.cat([warm,unmarked],-1).cpu(),'text_logp':selected_logp(text,generated[:,:1]),'audio_logp':audio,'metrics':metrics},args.out/(clip+'.pt'))
            profile=eos_observation(generated[0,0].tolist(),tok.pad_id(),tok.eos_id(),clip)
            if profile:
                eos_profiles.append(profile)
            rows.append({'clip_id':clip,**metrics})
            print(json.dumps(rows[-1]),flush=True)
            (args.out/'progress.json').write_text(json.dumps({'status':'INCOMPLETE','clips':rows},indent=2)+'\n')
    receipt={'identities':identity,'replay_source_sha256':digest(Path(__file__)), 'core_source_sha256':digest(Path(__file__).with_name('core.py')),'diagnostics_source_sha256':digest(Path(__file__).with_name('diagnostics.py')),'eos_profiles':eos_profiles,'status':'PASS' if all(r['status']=='PASS' for r in rows) else 'FAIL','tolerance_policy':'Unchanged predeclared 0.05; controls are diagnostic, no automatic tolerance fitting','seed':args.seed,'clips':rows,'atol':args.atol,'pad_penalty':2,'dtype':args.dtype,'tf32':False,'requested_clip_ids':ids,'clip_selection':'explicit' if args.clip_ids else 'pilot-prefix','diagnostic_only':args.dtype=='float32','graphs':'disabled for capture','steps':'full input duration + 10s; no early stop','peak_allocated_bytes':torch.cuda.max_memory_allocated() if args.device.startswith('cuda') else 0}
    if args.text_gate_only:
        receipt['legacy_all_channel_status']=receipt['status']
        receipt['policy']=POLICY
        receipt['artifacts']={clip:digest(args.out/(clip+'.pt')) for clip in ids}
        receipt['source_hashes']={p.name:digest(p) for p in Path(__file__).parent.glob('*.py')}
        receipt['status']='FAIL'
        try:
            numerical(receipt);receipt['status']='PASS'
        except ValueError as error:
            receipt['failure']=str(error)
    (args.out/'gate.json').write_text(json.dumps(receipt,indent=2)+'\n')
    if receipt['status']!='PASS':
        raise SystemExit(1)


if __name__=='__main__':
    main()
