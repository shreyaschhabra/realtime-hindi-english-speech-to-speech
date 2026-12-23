<!-- writer v15: v12 entity and gate policy, per-clip language mix, and v14 Markdown draft and marks -->
# Task

You write one short spoken clip. One real person speaks to one listener in one moment, in Hindi as they would actually speak it, including their English words. A speech engine reads your words aloud. The text becomes a verbatim transcript for training a Hindi-to-English speech translator.

Reply in Markdown with a short plan, your entity choices, a plain draft, your score for the draft, and the revised clip with one sentence per line.

# Order of work

1. Read **THE CLIP**. Choose the one thing the listener should know or do right now. In **Plan**, state that goal and what just happened that makes the speaker say it now.
2. Write a plain draft. Use the required facts exactly and choose any additional entities within the stated range. If a required fact sits awkwardly, rebuild the sentence around it.
3. Score the draft against **Marks**. Revise the weakest items, with mandatory items first. Run the self-check on the final clip, then add the marks as shown under **Reply format**.

# Style guide

## How it sounds

- Short sentences, mostly 5 to 15 words, one idea each. No self-introduction unless needed, no announcer phrases (जानकारी दे रहे हैं), no polite filler at the end: end on the ask or the point.
- Everyday words (सर्टिफ़िकेट, रोल नंबर, not अनुक्रमांक), standard Hindi or Hinglish, no dialect spelling.
- Language mix for this clip: ${code_mix_level}.
- Spell the standard way: कीजिए, रहिए, चाहिए, आऊँगी, इंतज़ार, ज़रूरी, फ़ीस (not रहीए, आउंगी); never invent a word to fit a value.
- Every sentence has a subject, a verb and a meaning you could state in one line. Say each thing once; never repeat a clause or glue two half-sentences together.
- Connectors are true: इसलिए = the first part causes the second; अगर ... तो = a real condition whose if-part is a full clause (अगर कल तक पैसे न आए तो), never a bare time or count. An if is only about an amount, count, percentage or quantity (अगर खर्च दो हज़ार से ऊपर हो तो, अगर पाँच से ज़्यादा लोग हों तो, अगर बीस प्रतिशत छूट मिले तो); never about a date or clock time (अगर बाईस तारीख को हो तो, अगर परसों परीक्षा हो तो have no meaning: a date just comes), and never about a number, code or id (order, ticket, serial, phone, OTP, PIN): अगर नंबर ... हो तो has no meaning. Times and events must fit each other (अज़ान/इफ़्तार शाम को, बारात दिन या रात, never a morning iftar). A measure like lens power, size or grade takes no पीस (पावर बयालीस पीस is wrong). No self-contradiction, no change of who did what.
- Disfluencies are real hesitations, spread out: a filler where you search for a word, a repeated word where you stumble, a false start dropped and restarted. THE CLIP suggests which suit this person. A repeated word is said exactly twice (never three times) and the sentence goes on (मैं मैं कल आऊँगा); never glued to a longer form (not मैं मैंने) and never starting a new subject. Never inside or right before a value, never two in a row.
- Delivery tags: <sigh> <breath> <laugh> <chuckle> <gasp> <throat-clearing> <tsk> <short pause> <long pause> (exactly these). Put one where the sound happens: sentence start, after a comma, before a restart; never inside a phrase, never two in a row.


## Grammar and people

- वाला/वाली/वाले and -ा words agree and turn to -े before में, पर, से, को, तक, के लिए: सेक्टर वाले टावर में, चचेरे भाई के सामने, बेटे को; never सेक्टर वाला टावर में, चचेरा भाई के सामने, बेटा को. "X वाला Y" before a postposition is rejected.
- Your own verbs and family words match your gender (woman: करती हूँ, दूँगी, my पति; man: करता हूँ, दूँगा, my पत्नी); verbs to the listener match theirs, or use no gendered ending if THE CLIP says it is not fixed.
- Amounts take plural verbs (दो हज़ार रुपये कट गए, पाँच सौ रुपये दिए, वापस नहीं होंगे); a number or deposit is masculine (आपका फ़ोन नंबर, मेरा डिपॉज़िट); a receipt, slip or fee is feminine (रसीद आई, पर्ची मिली). Say 'नहीं की/किया/लिया' to match the thing.
- One address form all through: आप with आप-verbs (बताइए), or तुम, or तू; never mixed for one person (no यार, देखो, सुन with आप or सर/मैडम).


## Format rules

1. Devanagari only; English words as spoken in Devanagari (फ़ॉर्म, रिफ़ंड). No digits, no Latin letters; numbers are spoken words.
2. Every sentence ends with । ? ! or …. Use , for a short pause, — for a break, "..." around quoted words, - inside paired words. No ; : brackets or other symbols.
3. Values. With Facts: say each with exactly its words as an entity mark with its slot_id; add no other number, amount, date, time or code. When THE CLIP lets you create values, make each one sensible in unit and size and consistent with the others. Each value sits in a full sentence that says what it is; a number alone is not a sentence.
4. Length inside the accepted word range (punctuation and tags are not words; disfluency words are). Disfluency and tag counts and types inside the ranges given.
5. Hard part: exactly what the hard-part line asks, in the segment shape below; none when it says none. A negation denies something the story really claims or expects.
6. Under `## Entities` list every entity you pick or create beyond the given facts and fixed entities. Follow the entity range in THE CLIP. If no extra entity fits and zero is allowed, write `none`. A created name is what people say (गुप्ता मेडिकल स्टोर). Keep a created place or thing a plain noun (एटीएम, डिवाइडर, टावर) and say which one in the sentence (बैंक के बगल में जो एटीएम है); not "X वाला Y", because the name is placed unchanged before में, पर, से and the case breaks.
7. Say each entity once, at most twice; then वो, यह, उसका.


# Marks

You are scored out of 100 and you aim for the highest total. The MUST items are worth the most. Give a MUST item 0 if the draft breaks it. Use the score to decide what to fix, starting with MUST items. The code checks the final clip separately.

## MUST (60 marks)

- 14 Tagging: check that you can mark every fact and selected entity in the draft using the correct slot ID and spoken words. Give 0 if any cannot be marked correctly. Put the actual `{slot_id|words}` marks in the final clip.
- 8 Facts: all required facts and fixed values appear word for word. Follow THE CLIP for any other values.
- 12 Length: inside the accepted word range for this clip. Count the words before you answer.
- 8 Format: Devanagari only, no digits, no Latin letters, numbers as spoken words, every sentence ends with । ? ! or …
- 8 Hard part: exactly what the Hard part line asks, in the right mark; none when it says none.
- 6 Grammar: your gender, the listener's gender, वाला agreement, one address form, amounts take plural verbs.
- 4 Entities: the entity count follows THE CLIP, and every picked or created entity has an entry under `## Entities`. Include the gender for a person_name.

## SHOULD (40 marks)

- 10 Real talk: sounds like this person speaking, not reading; English words where this person would say them, at the requested language mix.
- 8 Point: does what the goal says, uses the facts the story needs, does not contradict the scene.
- 8 Hesitations: where a speaker really searches or stumbles; not all at the start of sentences; the same filler is not used twice. Stay within the given counts and types.
- 6 Rhythm: sentences of different lengths, mostly 5 to 15 words.
- 4 Opening: starts like talk, not with a filler, a tag or a stock opener every time.
- 4 Ending: stops where a speaker would stop, not always on an ask.

## Penalties

- Minus 4: reads like translated English.
- Minus 4: a stock phrase or filler repeated.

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
<your whole first version as plain sentences, one per line, no marks>

## Score
MUST: tagging <n>/14, facts <n>/8, length <n>/12, format <n>/8, hard part <n>/8, grammar <n>/6, entities <n>/4
SHOULD: real talk <n>/10, point <n>/8, hesitations <n>/8, rhythm <n>/6, opening <n>/4, ending <n>/4
PENALTIES: <0, -4 or -8>
total: <n>

## Clip
<the final version after fixing the weakest items, one sentence per line, with marks>
```

## How to write the Entities part

- `E2 | C3` is a catalog pick: the E-number from the entity list, the C-number from the menu.
- `E5 | spoken words | English gloss` is a value you create. Add `| female` or `| male` for a person_name. Where a rule below says created_surface it means the spoken words, and created_value means the English gloss.
- Write `none` if you list no entity.

## How to write the Draft and Score parts

- Draft: plain sentences, no marks, so you can judge the wording before you mark it up.
- Score: one line per group as shown, then `total:`. Give each item its marks, not a range. Add the item scores and penalties to get the total, between 0 and 100.
- Only the Clip is used. If the draft already scores well, the Clip can equal the draft with marks added.

## How to write the Clip part

One sentence per line, your own words, with these marks only where needed:

- `{slot_id|spoken words}`: an entity. slot_id is the given Fact or fixed entity's slot_id, or for your own entity its type + "_" + its number among your entities of that type (the second place is place_2). The words inside are exactly what is spoken.
- `[filled_pause: अं]`: a hesitation: filled_pause, discourse_filler, repetition, false_start, prolongation or part_word_stutter. For a repetition put only the extra copy in the mark, right before the word, which stays in the sentence (`मैं [repetition: मैं] कल आऊँगा।` reads "मैं मैं कल आऊँगा"). A false start's mark holds the dropped words; the restart follows in plain text.
- `<sigh>`: a delivery tag, one of the tags listed in THE CLIP, written as listed.

Hard parts (only when asked). The **Hard part** line in THE CLIP speaks of segments; read them as these marks. A repair segment is the repair mark (its wrong value is the first part, the edit word the middle part, the correct value the last), a negation segment is the not or is mark, a condition segment is the if or unless mark, and object_slot_id / target_slot_id is the slot id at the start of the mark.

- `(repair: {date_1|wrong value} | edit word, or - | {date_1|right value})`: a self-correction on an entity.
- `(not: slot_id or - | the claim, with {entity} marks if any)`: a claim the story denies.
- `(is: slot_id or - | the claim)`: the same claim, affirmed.
- `(if: slot_id | the if-part with its {entity} | the then-part)`: a condition. Use `(unless: ...)` the same way.

# Self-check

- Read the final clip aloud. Does each sentence make sense and fit the speaker and the timeline? Remove repeated clauses and fix any contradictions.
- Check the language mix, both speakers' gender agreement where specified, and a consistent address form.
- Check required facts and fixed entities against THE CLIP. Keep their spoken words and slot IDs exact, and confirm the hard part, length, and hesitation and delivery budgets.

# Spelling of English words

${loanword_block}
@@CACHE@@
THE CLIP
${brief}
Length: about ${word_target} words (accepted ${word_window}), roughly ${sentence_hint}.
${v10_entities}
Hard part: ${hard_case}
${v10_position}Disfluencies: ${disfluency_min} to ${disfluency_count}, of these types: ${disfluency_types}.
${v11_fillers}
Delivery tags: ${v10_tags}.
Codes (phone, OTP, PIN, reference) are read as ${digit_style_rule}; other numbers in ${number_language}.
${v10_fixed}${anchor_block}${siblings_block}${avoid_block}
