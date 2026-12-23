"""Pilot timing convention approved on hub #8, not a PS requirement."""
import math

FR=12.5
CONTRACT='real-hi-word-end+0.5s;ceil-12.5Hz;consecutive-SP;serialize-v1'


def schedule_encoder(tokenizer):
    # SentencePiece dynamically wraps encode on some releases, losing __self__.
    def encode(text): return tokenizer.encode(text)
    encode.tokenizer=tokenizer
    return encode


def content_schedule(golden, manifest, encode, schedule="fast"):
    if schedule not in golden.get("alignments", {}):
        raise ValueError("unsupported or missing word-anchored schedule")
    if schedule=="aligned-v0":
        from .aligned import content_schedule as aligned_schedule
        return aligned_schedule(golden,manifest,encode)
    words=manifest['hi_words']
    if golden['hindi']['words'] != [w['w'] for w in words]:
        raise ValueError('Hindi word identity mismatch')
    if not words or any(not math.isfinite(w['end']) or w['end']<w['start'] for w in words):
        raise ValueError('invalid Hindi word times')
    chunks=golden['alignments'][schedule]
    if not chunks or chunks[-1]['after_word']!=len(words):
        raise ValueError('missing final Hindi boundary')
    frames=[]
    cursor=0
    previous=0
    pacing=[]
    for chunk in chunks:
        k=chunk['after_word']
        if not isinstance(k,int) or not previous < k <= len(words):
            raise ValueError('nonincreasing/out-of-range after_word')
        previous=k
        text=chunk['en']
        if not isinstance(text,str) or not text.strip():
            raise ValueError('blank English alignment chunk')
        tokens=list(encode(text))
        if not tokens:
            raise ValueError('empty encoded chunk')
        ready=words[k-1]['end']+.5
        start=max(cursor,math.ceil(ready*FR))
        frames.extend((start+i,int(t)) for i,t in enumerate(tokens))
        cursor=start+len(tokens)
        # Sanity comparison only: never changes token timing.
        letters=sum(c.isalnum() for c in chunk['en'])
        pacing.append({'letters':letters,'token_span_s':len(tokens)/FR,
                       'letters_per_s':letters/(len(tokens)/FR),'bulbul_reference_letters_per_s':19.5})
    if not frames:
        raise ValueError('no content tokens')
    end=words[-1]['end']
    return frames, {'first_token_s':frames[0][0]/FR,
                    'last_token_s':frames[-1][0]/FR,
                    'first_minus_hindi_end_s':frames[0][0]/FR-end,
                    'last_minus_hindi_end_s':frames[-1][0]/FR-end,
                    'pacing_sanity':pacing,
                    'last_content_frame':frames[-1][0],
                    'input_end_marker_frame':math.ceil(manifest['duration']*FR) if 'duration' in manifest else None,
                    'last_content_before_input_end':frames[-1][0]<math.ceil(manifest['duration']*FR) if 'duration' in manifest else None}


def text_stream(frames, pad, eos_profile):
    """EOS spacing copied from a successful base replay, never assumed."""
    if eos_profile.get('status')!='observed-base-replay' or not eos_profile.get('source_clip'):
        raise ValueError('observed base replay EOS profile required')
    gap=eos_profile['gap_after_last_content_frames']
    eos=eos_profile['eos_id']
    if not isinstance(gap,int) or gap<1 or eos==pad:
        raise ValueError('invalid observed EOS profile')
    if any(t in (pad,eos) for _,t in frames):
        raise ValueError('content contains special token')
    end=frames[-1][0]+gap
    result=[pad]*(end+1)
    for f,t in frames:
        result[f]=t
    result[end]=eos
    return result


def eos_observation(tokens, pad, eos, clip):
    """Raw-clock gap is invariant to the text-stream delay offset."""
    if eos not in tokens:
        return None
    stop=tokens.index(eos)
    content=[s for s,t in enumerate(tokens[:stop]) if t>pad]
    if not content:
        return None
    return {'status':'observed-base-replay','source_clip':clip,'eos_id':eos,
            'gap_after_last_content_frames':stop-content[-1],
            'raw_eos_frame':stop,'raw_last_content_frame':content[-1]}
