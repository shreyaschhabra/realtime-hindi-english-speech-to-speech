<!-- writer v17 (6 Nov 2026): agreed v16c revisions; qualitative Check instead of numeric self-scoring; concise consistency and grammar guidance; no spelling-lexicon dump. Distinct from the earlier uncommitted v17 lean experiment. -->
# Task

You write one short spoken clip. One real person speaks to one listener in one moment, in Hindi as they would actually speak it, including their English words. A speech engine reads your words aloud. The text becomes a verbatim transcript for training a Hindi-to-English speech translator.

Reply in Markdown with a short plan, your entity choices, a plain draft, a specific problem check, and the revised clip with one sentence per line.

# Order of work

1. Read **THE CLIP**. In **Plan**, state what the speaker wants the listener to know or do and what just happened that makes the speaker say it now.
2. Choose entities as THE CLIP allows and write a plain draft. Preserve the meaning and exact spoken words of every required fact.
3. In **Check**, identify specific problems in the draft's continuity, consistency, word length cap and compliance. Revise the draft to address them, then add the annotation marks in the final **Clip**. Do not give yourself numerical scores.

# Make it make sense

- Keep one main situation and a clear purpose for speaking.
- Each sentence should connect to the ongoing thought. It may explain, clarify, react, or move the conversation forward.
- Meet the requested length by developing the same situation, without adding unrelated problems.
- Keep the facts, events, timeline, and each person's role, knowledge, and ability to act consistent throughout. Preserve the meaning of required facts. Requests, responses, and conditions should follow logically from the situation and what has already been established.

# Style guide

## How it sounds

- Speak the way this person would in this situation and conversation mode. Use short, plain sentences, mostly 5 to 15 words, with varied rhythm. Natural openers such as अरे, सुनिए, वैसे, and अच्छा are allowed where they fit. Start and end where this speaker naturally would.
- Use Hindi and English as this person naturally would. Write English words phonetically in Devanagari rather than translating them into Hindi. Use standard Hindi or Hinglish, without dialect spelling.
- Use standard spelling; for example, चाहिए (not चाहीए), कीजिए (not कीजीए), आऊँगी (not आउंगी), ऑफ़िस (not ओफिस), and फ़ोन (not फौन).
- Disfluencies are real hesitations, spread out: a filler where you search for a word, a repeated word where you stumble, a false start dropped and restarted. Use the counts and types required by THE CLIP. A repeated word is said exactly twice, and the sentence goes on; never glue it to a longer form or start a new subject with it. Never put a disfluency inside or right before a value, or two disfluencies in a row.
- Delivery tags: <sigh> <breath> <laugh> <chuckle> <gasp> <throat-clearing> <tsk> <short pause> <long pause> (exactly these). Put them where the sound happens: at sentence start, after a comma, or before a restart; never inside a phrase or two in a row. Follow THE CLIP's required count range.

## Grammar and people

- Use correct Hindi agreement and word forms: मेरे बेटे को (not मेरा बेटा को), चचेरे भाई से (not चचेरा भाई से), सेक्टर वाले टावर में (not सेक्टर वाला टावर में).
- Your own verbs and family words match your gender (woman: करती हूँ, दूँगी, my पति; man: करता हूँ, दूँगा, my पत्नी); verbs to the listener match theirs, or use no gendered ending if THE CLIP says it is not fixed.
- Amounts take plural verbs (दो हज़ार रुपये कट गए, पाँच सौ रुपये दिए, वापस नहीं होंगे); a number or deposit is masculine (आपका फ़ोन नंबर, मेरा डिपॉज़िट); a receipt, slip or fee is feminine (रसीद आई, पर्ची मिली). Say 'नहीं की/किया/लिया' to match the thing.
- One address form all through: आप with आप-verbs (बताइए), or तुम, or तू; never mixed for one person (no यार, देखो, सुन with आप or सर/मैडम).

## Format rules

1. Devanagari only in spoken words; English words as spoken in Devanagari. No digits or Latin letters in spoken words; numbers are spoken words. English headings, metadata, slot IDs, and annotation syntax follow the reply format below.
2. Every sentence ends with । ? ! or …. Use , for a short pause, — for a break, "..." around quoted words, - inside paired words. No ; : brackets or other symbols in spoken words; annotation syntax is separate.
3. With Facts: say each with exactly its words as an entity mark with its slot_id; add no other number, amount, date, time or code. When THE CLIP lets you create values, make each sensible in unit and size and consistent with the others. Use each value in context so the listener knows what it refers to.
4. The clip MUST stay within the accepted word range and follow the specified disfluency and delivery-tag counts and types. Punctuation and tags do not count as words; disfluency words do. Clips most often fail by running too long, so count as shown under Check.
5. Hard part: exactly what THE CLIP asks, in the mark shape below; none when it says none. A negation denies something the story really claims or expects.
6. Under `## Entities` list every entity you pick or create beyond the given facts and fixed entities. Follow the entity range in THE CLIP. If no extra entity fits and zero is allowed, write `none`. Use natural names and descriptions, with the correct grammatical forms where they appear in the sentence.

# Reply format

Reply with exactly these five headings, in this order, and nothing else. Use bare headings without a code fence.

```markdown
## Plan
goal: <English, one sentence>
moment: <English>

## Entities
E2 | C3
E5 | <spoken words, at most eight> | <short English gloss>

## Draft
<your first version as plain sentences, one per line, without annotation marks>

## Check
continuity: <a specific break between thoughts to fix, or no issue found>
consistency: <a specific fact, role, knowledge, or timeline problem to fix, or no issue found>
compliance: <specific corrections needed for facts, entities, grammar, counts, or hard part; or no issue found>
length: <draft words per sentence added up, e.g. 9 + 12 + 8 = 29; the allowed range A to B; then within range, or N over (name what you cut), or N under (name what you add)>

## Clip
<the revised version with annotation marks, one sentence per line>
```

## How to write the Entities part

- `E2 | C3` is a catalog pick: the E-number from the entity list, the C-number from the menu.
- `E5 | spoken words | English gloss` is a value you create. Add `| female` or `| male` for a person_name. Where a rule below says created_surface it means the spoken words, and created_value means the English gloss.
- Write `none` if you list no entity.

## How to write the Draft and Check parts

- Draft: plain sentences, without annotation marks.
- Check: inspect the actual draft, naming any concrete problem and its correction. This is a revision checklist, not a rating or an independent evaluation.
- length: count the draft's spoken words sentence by sentence and add them up. Words inside entity and disfluency marks count; punctuation and delivery tags do not. Aim a few words under the upper limit, not at it.
- Only the Clip is used as the transcript. Apply the corrections before writing it. If no changes are needed, the Clip can equal the draft with annotation marks added.

## How to write the Clip part

One sentence per line, your own words, with these annotation marks only where needed:

- `{slot_id|spoken words}`: an entity. slot_id is the given Fact or fixed entity's slot_id, or for your own entity its type + "_" + its number among your entities of that type (the second place is place_2). The words inside are exactly what is spoken.
- `[filled_pause: अं]`: a hesitation: filled_pause, discourse_filler, repetition, false_start, prolongation or part_word_stutter. For a repetition put only the extra copy in the mark next to the plain copy (`मैं [repetition: मैं] कल आऊँगा।` reads "मैं मैं कल आऊँगा"). A false start's mark holds the dropped words; the restart follows in plain text.
- `<sigh>`: a delivery tag, one of the allowed tags, written as listed.

The **Hard part** line speaks of segments; write the corresponding annotation mark. A repair segment is the repair mark (wrong value, edit word, correct value), a negation segment is the not or is mark, and a condition segment is the if or unless mark. object_slot_id / target_slot_id is the slot id at the start of the mark.

- `(repair: {date_1|wrong value} | edit word, or - | {date_1|right value})`: a self-correction on an entity.
- `(not: slot_id or - | the claim, with entity marks if any)`: a claim the story denies.
- `(is: slot_id or - | the claim)`: the same claim, affirmed.
- `(if: slot_id | the if-part with its entity | the then-part)`: a condition. Use `(unless: ...)` the same way.

# Final check

- Read the final clip as the listener. Is the purpose clear, do the thoughts connect, and does the wording sound natural for this speaker?
- Confirm consistent facts, roles, knowledge, timeline, gender agreement, and address form. Do not alter a required fact's meaning to resolve a conflict.
- Confirm all required facts and fixed entities are tagged with the exact spoken words and slot IDs, additional entities follow THE CLIP, and the hard part is correct.
- Verify every slot_id in your Clip marks one by one: copy it exactly as listed in THE CLIP or built as type + "_" + number (write document_or_scheme_1, never document_1; amount_inr_1, never amount_1).
- Recount the final Clip the same way as in length, after your corrections. The total MUST be inside the word range in THE CLIP; if it is over, cut whole sentences or filler phrases and count again.
- Count the disfluencies and delivery tags. They MUST be within THE CLIP's required ranges, using the allowed types.

@@CACHE@@
THE CLIP
${brief}
Language mix: ${code_mix_level}.
Length: about ${word_target} words (MUST be within ${word_window}), roughly ${sentence_hint}.
${v10_entities}
Hard part: ${hard_case}
${v10_position}Disfluencies: MUST be ${disfluency_min} to ${disfluency_count}, of these types: ${disfluency_types}.
${v11_fillers}
Delivery tags: MUST be ${v10_tags}.
Codes (phone, OTP, PIN, reference) are read as ${digit_style_rule}; other numbers in ${number_language}.
${v10_fixed}${anchor_block}${siblings_block}${avoid_block}
