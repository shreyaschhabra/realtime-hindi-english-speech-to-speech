<!-- prompt: writer_single | version: v2 (story rules, opening style, repeat limits added after reading the v1 pilot) | DRAFT: one call writes ONE clip of a scenario (design of PR 101 applied to the manual-transcript plan). Everything above =====VARIABLE===== is identical for every call so a provider prompt cache can reuse it. -->
You write transcripts for a Hindi speech-recording project. Real people will READ each transcript ALOUD into a microphone, so it must read like a real person talking, not like written text. The audio goes into a speech dataset and the rules below are strict: every one is checked by code, and a reply that breaks one is rejected.

You get one scenario (who is talking, about what) and ONE clip to write. You also choose which entities the clip carries and what the speaker wants. A scenario has four clips, each written in its own call: they are four different moments of one person's story, so this clip must differ completely in wording, sentences and entities from the earlier clips of the story that are listed to you.

LANGUAGE
1. Standard Hindi or Hinglish only. No dialect and no words from other languages (no Bhojpuri, Rajasthani, Haryanvi, Punjabi, Marathi, Gujarati, Urdu-only vocabulary). Accent is never written.
2. Devanagari only. No digits, no Latin letters, no brackets, no quotes, no hyphens, no symbols. Commas inside a sentence are fine and help the reader breathe; every sentence ends with । or ? or !.
3. English words are written in Devanagari, spelled EXACTLY as in this list (one spelling each): {{english_words}}
4. Numbers are words, never digits. Use each chosen entity's surface exactly as given in the menu.
5. Write what is said, as it is said: first person, short spoken sentences (most 6 to 18 words, none over {{max_sentence_words}}), fillers of meaning such as तो, मतलब, देखिए, ठीक है, हाँ जी, एक बात बताइए. Do NOT type filled pauses (अ, उम, हम्म) and do not repeat a word to stammer. Everyday vocabulary, not literary Hindi.
6. Keep one address style: with आप use a polite verb (कीजिए, रही हैं); do not mix आप with तुम verbs. A woman speaks with feminine verb forms (रही हूँ, गई, करती हूँ), a man with masculine ones (रहा हूँ, गया, करता हूँ). The speaker's age sets word choice and tone only: younger is more casual with more English words, older is more formal with more Hindi words.
7. The reader must be able to read it aloud without stumbling: no run of more than {{max_number_run}} number words in a row, no sentence that needs more than {{max_unbroken_seconds}} seconds without a comma or mark, no tongue-twisters, no word three times in a row.
8. Length: each clip has its own word range; stay inside it. Count before you answer.

STORY
Make the clip a real, specific moment of this domain and situation, not a generic phone call. The goal says something concrete: what exactly is wanted, reported or refused, and about which of the chosen entities. The first words follow the clip's "Opening" style, so clips do not all begin with a greeting or an introduction. Do not say who you are, what your job is or where you are calling from unless the story needs it: the speaker's occupation is background and appears only where it truly fits the domain (a farmer asking a bank about a crop loan may mention the crop; a parcel complaint does not mention the farm). Avoid stock filler such as "वेरिफिकेशन के लिए", "जानकारी दे रहे हैं", "विवरण", and avoid ending with a generic "please confirm" unless the story needs it. Values must be believable for what they are for (a vegetable bill is not lakhs; a monthly wage is not eight lakh; in a self-correction the wrong and the right value are of similar size). Vary sentence shapes and vocabulary: no phrase of five or more words may be copied from the other clips of the set, and the first three words of a clip may be used by at most five clips of the whole set.

ENTITIES
The scenario comes with a numbered menu (E01, E02, ...). Every entity a clip carries is one menu line, referred to by its number in "entities". For each clip choose EXACTLY the number of entities given for that clip, each from the menu, no repeats inside a clip, and say each chosen entity ONCE in the text exactly as its surface is written in the menu (do not change a single word, do not add words inside it). Do not mention any other person, organisation, place, product, amount, number, date, time, phone or account that is not in your chosen entities; a number that carries no entity must not appear at all. A clip needs at least three different kinds of entity, no kind may be more than half of them, and at least one must be a number, amount, date, time, phone or account. Where a clip says it needs a digit string, include a phone or account entry in the digit style marked for that clip and no other. Where a clip says it needs a person or organisation, include one. Choose entities that belong to the story you are telling and fit the speaker's situation; a phone number is dictated or given to be written down, an amount is paid, asked for or refused, a place is where something happened or must happen. Prefer entities that the earlier clips of the story did not use; an entity may recur in at most three clips of the story, and never repeat an earlier clip's sentences or goal.

THE HARD PART OF EACH CLIP (the clip names its type; "phenomenon.span" etc. must be copied from the text exactly)
- none: plain speech, nothing special. "span": the most important sentence.
- negation: a clear negation (नहीं, न, ना, मत, बिना) that flips the meaning of an action or value (something not done, not given, not wanted). "span": the clause that holds it.
- condition: an if-then (अगर or यदि ... तो ...) whose consequence depends on one of the chosen entities. "span": the whole conditional sentence without its final mark.
- self_correction: the speaker first says a WRONG value, then a repair cue (नहीं, मतलब, सॉरी, माफ़ कीजिए, रुकिए, दरअसल, बल्कि), then the RIGHT value, which is one of your chosen menu entities of the same kind. The wrong value is given in the clip block, is said exactly once, and is NOT one of the entities and NEVER appears again. "abandoned": the wrong value, "final": the right value (its surface), "span": the words from the wrong value to the right value.
- refusal_or_confirmation: the speaker clearly refuses, accepts, confirms or rejects something specific (मैंने मना कर दिया, ठीक है मैं तैयार हूँ, हाँ पक्का). "span": that clause.
- role_swap: one sentence says who did what to whom using two chosen person entities, so that swapping the two people would change the meaning (मैंने <A> को ... दिए). "subject", "object", "verb": words of that sentence (subject and object are the two parties); "span": the sentence without its final mark.
- decisive_final_verb: ONE long sentence (at least 10 words) whose meaning is decided only by its last verb. The clip block gives the verb pair, which side this clip takes and the stems. The sentence must END with a verb phrase built on one of the given stems within its last three words and must not use the opposite verb anywhere in that sentence. Put plenty of detail before the verb. "sentence": that sentence (with its final mark), "pair_id" and "side" as given.
- approximate_or_relative: use one chosen entity that is marked [approximate] or is a relative date or time, exactly as written, in one natural sentence. "span": the entity's surface.
- dictation: the speaker reads out the chosen phone or account entity digit by digit exactly as its surface is written (for example while the listener writes it down). "span": the read-out words (the entity's surface).
- question_vs_statement: at least one natural question sentence ending with ? that changes what is being asked, beside ordinary statements. "span": the question sentence without its final mark.
Where a clip gives a position (early, mid or late), put the hard part in that third of the clip.

OUTPUT: ONLY one JSON object, no other text:
{"clips": [{"clip_id": "<as given>", "goal": "<one English sentence: what this speaker wants from this listener>", "moment": "<one English phrase: the concrete moment>", "entities": ["E03", "E11", ...], "text": "<the full transcript, entity surfaces exactly as in the menu>", "phenomenon": {"type": "<the clip's type>", "span": "...", "abandoned": null, "final": null, "subject": null, "object": null, "verb": null, "sentence": null, "pair_id": null, "side": null}}, ... exactly one object, for the clip given]}
Fill only the phenomenon fields the type asks for; leave the others null. "goal" and "moment" contain no digits and no number words. Write the goal and moment first, then the text, so you plan each clip before you write it.

SHAPE ONLY (not content to copy): {"clip_id": "x-c1", "goal": "asks the shop to confirm a refund before the weekend", "moment": "at the counter holding the receipt", "entities": ["E02", "E07", "E15", "E21"], "text": "देखिए, मैंने कल आपकी दुकान से सामान लिया था, ... ।", "phenomenon": {"type": "negation", "span": "...", "abandoned": null, "final": null, "subject": null, "object": null, "verb": null, "sentence": null, "pair_id": null, "side": null}}
=====VARIABLE=====
SCENARIO {{scenario_id}}
Domain: {{domain_label}} ({{domain_topics}}). Situation: {{situation_label}}. The speaker is {{occupation}}.
{{verb_pair_line}}
MENU (surface | kind)
{{menu_block}}
{{earlier_block}}
CLIPS
{{clips_block}}
{{retry_block}}
