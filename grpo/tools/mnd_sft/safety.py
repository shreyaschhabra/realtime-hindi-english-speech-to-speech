"""Explicit experiment guards; thresholds are operational choices, not evidence."""
import json
import math
import os
import shutil
import subprocess
from pathlib import Path
import time
import torch


def atomic_json(path, value):
    path=Path(path)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,indent=2)+'\n')
    os.replace(tmp,path)


def loss_guard(history, baseline, window, rise_percent=0.):
    if window < 1 or rise_percent < 0 or not math.isfinite(rise_percent):
        raise ValueError('positive loss window and finite nonnegative rise required')
    if not math.isfinite(baseline) or any(not math.isfinite(v) for v in history):
        raise ValueError('nonfinite loss')
    if len(history)>=window and all(v>baseline*(1+rise_percent/100) for v in history[-window:]):
        raise ValueError('loss above step-0 limit for full configured window')


LOSS_POLICY='first-window-vs-recent-mean-two-se-v2'


def noise_loss_guard(history, window, rise_percent=0.):
    """Operational noise screen; no IID or sequential false-alarm guarantee.

    First window is frozen calibration; compare only disjoint recent windows.
    Margin is two SE of a difference, calibrated ONLY on first-window noise.
    Step-0 single-row loss is excluded. Nonfinite values fail immediately.
    """
    import statistics
    if window < 2 or not math.isfinite(rise_percent) or rise_percent < 0:
        raise ValueError('noise guard requires window >=2 and finite nonnegative rise')
    if any(not math.isfinite(v) for v in history): raise ValueError('nonfinite loss')
    result={'policy':LOSS_POLICY,'calibration_steps':window,'observed_steps':len(history),
            'status':'CALIBRATING' if len(history)<window else 'WAITING_DISJOINT_WINDOW'}
    if len(history)<window: return result
    first=history[:window];mean=statistics.mean(first);sd=statistics.stdev(first)
    margin=2*sd*math.sqrt(2/window)
    limit=mean*(1+rise_percent/100)+margin
    result.update(calibration_mean=mean,calibration_sd=sd,two_se_margin=margin,limit=limit)
    if len(history)>=2*window:
        recent=statistics.mean(history[-window:]);result.update(recent_mean=recent,status='PASS')
        if recent>limit: raise ValueError('sustained mean loss rise above first-window two-SE limit')
    return result


def memory_guard(device, claim_gib, *, preflight=False):
    if claim_gib is None:
        return
    if not math.isfinite(claim_gib) or claim_gib<=0:
        raise ValueError('positive finite claim GiB required')
    if torch.device(device).type!='cuda':
        raise ValueError('GPU claim requires CUDA')
    cap=claim_gib*1024**3
    free,_=torch.cuda.mem_get_info(device)
    if preflight and free<cap:
        raise ValueError('instantaneous free GPU memory below declared claim')
    if torch.cuda.memory_reserved(device)>cap:
        raise ValueError('CUDA reserved memory exceeds declared cap')


def heartbeat(path, step, status='running'):
    disk_guard(Path(path).parent)
    atomic_json(path,{'step':step,'status':status,'unix_time':time.time()})


def disk_guard(path, minimum_bytes=15_000_000_000):
    """Team operational floor is decimal 15 GB, not a fitted memory estimate."""
    path=Path(path)
    while not path.exists(): path=path.parent
    free=shutil.disk_usage(path).free
    if free<minimum_bytes: raise ValueError('free disk below team floor 15 GB')
    return {'free_bytes':free,'minimum_bytes':minimum_bytes}


def team_disk_guard(team_root, minimum_bytes=15_000_000_000, quota_bytes=500_000_000_000):
    """Allocated bytes in the entire team directory, including every run."""
    root=Path(team_root).resolve(strict=True)
    try:
        measured=subprocess.run(['du','-s','-B1','--',str(root)],check=True,capture_output=True,text=True)
    except subprocess.CalledProcessError as error:
        raise ValueError('team disk measurement failed; unreadable/incomplete directory census: '+(error.stderr or str(error)).strip()) from error
    used=int(measured.stdout.split()[0])
    if used<0 or quota_bytes-used<minimum_bytes:
        raise ValueError('team directory exceeds 500 GB minus 15 GB reserve')
    return {'team_root':str(root),'used_bytes':used,'quota_bytes':quota_bytes,
            'remaining_bytes':quota_bytes-used,**disk_guard(root,minimum_bytes)}
