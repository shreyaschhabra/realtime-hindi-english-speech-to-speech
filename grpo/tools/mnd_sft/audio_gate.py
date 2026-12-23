"""Audio-side gate (red team #7, T-G12): the text stream can be right while the SPOKEN digits are wrong
(SFT-1: text right, audio digits wrong on 25/40 clips). Run Whisper on the OUTPUT wav, then score the
transcript with the same digit_reward.score used on the text stream.

Pure functions here (CPU, tested); `transcribe` is the only part that needs faster-whisper.
Row = {'id', 'hindi_words': [...], 'text': text-stream English, 'asr': Whisper transcript of the output wav}.
"""
import re
try:
    from . import digit_reward
except ImportError:  # run as a script from this folder
    import digit_reward


def _words(t):
    """Words with every spoken digit run collapsed into ONE token, so spelled digits ('nine eight')
    and Whisper's '98' count the same in WER (red team: NUMFIX text vs Whisper numerals)."""
    toks = re.findall(r"[a-z']+|\d+", t.lower().replace('-', ' '))
    out, cur, mul = [], '', 1
    for tok in toks:
        if tok in ('double', 'triple'):
            mul = 2 if tok == 'double' else 3
            continue
        if tok.isdigit():
            cur += tok * mul if len(tok) == 1 else tok
        elif tok in digit_reward.ED and tok not in ('o',):
            cur += str(digit_reward.ED[tok]) * mul
        else:
            if cur:
                out.append(cur)
                cur = ''
            if mul > 1:
                out.append('double' if mul == 2 else 'triple')
            out.append(tok)
        mul = 1
    if cur:
        out.append(cur)
    return out


def wer(ref, hyp):
    r, h = _words(ref), _words(hyp)
    if not r:
        return 0. if not h else 1.
    return digit_reward._edit(r, h) / len(r)


def digit_flags(row, min_len=4):
    """(text_exact, audio_exact) as 1./0., or None when the Hindi has no digit string."""
    t = digit_reward.score(row['hindi_words'], row['text'], min_len)
    if t is None:
        return None
    a = digit_reward.score(row['hindi_words'], row['asr'], min_len)
    return float(t['exact'] == 1.), float(a['exact'] == 1.)


def extra_digits(row, min_len=4):
    """Digit characters >= min_len spoken in the AUDIO transcript of a clip whose Hindi has no digit string (hallucinated numbers)."""
    return sum(len(x) for x in digit_reward.english_segments(row['asr']) if len(x) >= min_len)


def audio_report(rows, min_len=4, max_net_flips=-2, baseline_rows=None, max_wer_rise=0.02, max_empty=0):
    """Paired text->audio digit flips on the digit slice, text-vs-audio WER on every row, hallucinated digits on
    non-digit clips, and (with baseline_rows = the start checkpoint's rows for the same ids) PAIRED candidate-vs-baseline
    audio flips, so a candidate that breaks text AND audio together still trips (red team 0711).
    stop = net text->audio flips <= max_net_flips, OR net audio flips vs baseline <= max_net_flips,
    OR any empty ASR beyond max_empty, OR mean WER rose more than max_wer_rise over the baseline."""
    flags = [(r['id'], digit_flags(r, min_len)) for r in rows]
    flags = [(i, f) for i, f in flags if f is not None]
    good_to_bad = [i for i, (t, a) in flags if t == 1. and a == 0.]
    bad_to_good = [i for i, (t, a) in flags if t == 0. and a == 1.]
    wers = [wer(r['text'], r['asr']) for r in rows]
    wer_mean = sum(wers) / len(wers) if wers else 0.
    net = len(bad_to_good) - len(good_to_bad)
    empty = [r['id'] for r in rows if not r['asr'].strip()]
    nondigit = [r for r in rows if digit_flags(r, min_len) is None]
    halluc = [r['id'] for r in nondigit if extra_digits(r, min_len) > 0]
    rep = {
        'digit_clips': len(flags),
        'text_exact': sum(t for _, (t, _a) in flags),
        'audio_exact': sum(a for _, (_t, a) in flags),
        'text_right_audio_wrong': good_to_bad,
        'text_wrong_audio_right': bad_to_good,
        'net_flips': net,
        'wer_text_vs_audio_mean': wer_mean,
        'empty_asr': empty,
        'hallucinated_digit_clips': halluc,
    }
    stop = net <= max_net_flips or len(empty) > max_empty
    if baseline_rows is not None:
        base = {r['id']: digit_flags(r, min_len) for r in baseline_rows}
        cand = dict(flags)
        paired = [i for i in cand if base.get(i) is not None]
        worse = [i for i in paired if base[i][1] == 1. and cand[i][1] == 0.]
        better = [i for i in paired if base[i][1] == 0. and cand[i][1] == 1.]
        bw = [wer(r['text'], r['asr']) for r in baseline_rows]
        base_wer = sum(bw) / len(bw) if bw else 0.
        rep.update({'vs_base_audio_worse': worse, 'vs_base_audio_better': better,
                    'vs_base_net_audio_flips': len(better) - len(worse), 'base_wer_mean': base_wer})
        stop = stop or len(better) - len(worse) <= max_net_flips or wer_mean - base_wer > max_wer_rise
    rep['stop'] = stop
    return rep


def transcribe(wav_paths, model_dir, device='cpu', compute='int8'):
    """Whisper transcripts for output wavs (one at a time: clips over 30 s hallucinate in batches)."""
    from faster_whisper import WhisperModel
    m = WhisperModel(model_dir, device=device, compute_type=compute)
    out = {}
    for p in wav_paths:
        segs, _ = m.transcribe(p, language='en', beam_size=1, temperature=0, condition_on_previous_text=False)
        out[p] = ' '.join(s.text.strip() for s in segs)
    return out
