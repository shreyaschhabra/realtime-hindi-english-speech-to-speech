"""Exact ordered-word timestamp joins; no inferred or proxy word timing."""
import math
import unicodedata
from .convert_r11a import convert
from .targets import FR

SCHEDULE='aligned-v0'


def normalize(word):
    # Unicode punctuation only; retain symbols, digits and accents.
    return ''.join(c for c in word if not unicodedata.category(c).startswith('P')).casefold().strip()


def surface_words(text):
    parts=[];prefix=[]
    for word in text.split():
        if normalize(word):
            parts.append(' '.join(prefix+[word]));prefix=[]
        elif parts: parts[-1]+=' '+word
        else: prefix.append(word)
    if prefix: raise ValueError('punctuation-only English chunk')
    return parts


def convert_aligned(row,manifest,timestamp):
    target=convert(row,manifest)
    if timestamp.get('id')!=row['id']: raise ValueError('timestamp ID mismatch')
    chunks=target['alignments'].pop('r11a')
    phrases=[surface_words(c['en']) for c in chunks]
    expected=[normalize(w) for phrase in phrases for w in phrase]
    words=timestamp['words']
    if len(expected)!=len(words): raise ValueError('English normalized word-count mismatch')
    if expected!=[normalize(w['word']) for w in words]:
        raise ValueError('English same-count ordered-word mismatch')
    previous_start=-1.;previous_end=-1.
    duration=timestamp['duration']
    if isinstance(duration,bool) or not isinstance(duration,(int,float)) or not math.isfinite(duration) or duration<=0:
        raise ValueError('invalid English audio duration')
    for w in words:
        start=w['start'];end=w['end']
        if any(isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) for v in (start,end)) or not 0<=start<end<=duration:
            raise ValueError('invalid English word time')
        if start<previous_start or end<previous_end: raise ValueError('nonmonotonic English word time')
        previous_start=start;previous_end=end
    cursor=0
    for chunk,phrase in zip(chunks,phrases):
        used=words[cursor:cursor+len(phrase)];cursor+=len(phrase)
        if not used: raise ValueError('empty English word chunk')
        first=used[0]['start']
        chunk['word_timing']=[{'text':text,'start_s':w['start']-first,'end_s':w['end']-first} for text,w in zip(phrase,used)]
    target['alignments'][SCHEDULE]=chunks
    target['timing_policy']='word-count-and-ordered-word-identity;casefold-Unicode-punctuation-only;no-fallback'
    return target


def content_schedule(target,manifest,encode):
    chunks=target['alignments'][SCHEDULE]
    if target['hindi']['words']!=[w['w'] for w in manifest['hi_words']]: raise ValueError('Hindi word identity mismatch')
    if not chunks or chunks[-1]['after_word']!=len(manifest['hi_words']): raise ValueError('missing final Hindi boundary')
    frames=[];cursor=0;previous=0;collisions=0;sync_violations=0;spill=0;total_words=0;previous_chunk_end=0.;chunk_spills=0;chunk_waits=0;serialization_waits=0;previous_nominal_end=0.
    for chunk in chunks:
        boundary=chunk['after_word']
        if isinstance(boundary,bool) or not isinstance(boundary,int) or not previous<boundary<=len(manifest['hi_words']): raise ValueError('invalid Hindi chunk boundary')
        previous=boundary
        ready=manifest['hi_words'][boundary-1]['end']+.5
        if not math.isfinite(ready): raise ValueError('invalid Hindi word times')
        # End is exclusive: both the prior aligned duration and serialized tokens
        # delay the next chunk; never move a chunk before its Hindi sync point.
        chunk_waits+=previous_chunk_end>ready
        serialization_waits+=cursor/FR>max(ready,previous_nominal_end)
        start=max(ready,previous_chunk_end)
        word_rows=chunk['word_timing']
        if not word_rows or [normalize(w['text']) for w in word_rows]!=[normalize(w) for w in surface_words(chunk['en'])]:
            raise ValueError('aligned word payload differs from English chunk')
        nominal_end=start+word_rows[-1]['end_s']
        local_start=-1.;local_end=-1.
        for word in word_rows:
            ws=word['start_s'];we=word['end_s']
            if any(not isinstance(v,(int,float)) or isinstance(v,bool) or not math.isfinite(v) for v in (ws,we)) or not 0<=ws<we or ws<local_start or we<local_end:
                raise ValueError('invalid aligned word offsets')
            local_start=ws;local_end=we
            total_words+=1
            nominal=math.ceil(FR*(start+ws))
            tokens=list(encode(word['text']))
            if not tokens: raise ValueError('empty encoded word')
            for j,token in enumerate(tokens):
                desired=nominal+j;frame=max(cursor,desired)
                collisions+=frame>desired
                sync_violations+=frame<math.ceil(ready*FR)
                frames.append((frame,int(token)));cursor=frame+1
        chunk_spills+=cursor>math.ceil(nominal_end*FR)
        spill+=max(0,cursor-math.ceil(nominal_end*FR))
        previous_nominal_end=nominal_end
        previous_chunk_end=max(cursor/FR,nominal_end)
    if not frames or sync_violations: raise ValueError('empty schedule or token before Hindi sync')
    end=manifest['hi_words'][-1]['end'];marker=math.ceil(manifest['duration']*FR)
    return frames,{'first_token_s':frames[0][0]/FR,'last_token_s':frames[-1][0]/FR,
                   'first_minus_hindi_end_s':frames[0][0]/FR-end,'last_minus_hindi_end_s':frames[-1][0]/FR-end,
                   'last_content_frame':frames[-1][0],'input_end_marker_frame':marker,
                   'last_content_before_input_end':frames[-1][0]<marker,'pacing_sanity':[],
                   'serialized_collision_tokens':collisions,'content_tokens':len(frames),'english_words':total_words,
                   'alignment_chunks':len(chunks),'chunk_duration_spill_count':chunk_spills,
                   'chunk_wait_for_previous_count':chunk_waits,'chunk_wait_due_to_serialization_count':serialization_waits,
                   'aligned_duration_spill_frames':spill,'token_before_hindi_sync':sync_violations,
                   'overflow_after_input_marker_frames':max(0,frames[-1][0]-marker),
                   'overflow_after_audio_plus_10s_frames':max(0,frames[-1][0]-(marker+math.ceil(10*FR)))}
