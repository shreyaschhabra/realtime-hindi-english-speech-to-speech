# Lexicon review checklist (nothing here is reviewed yet)

Every file in this folder was written by the pipeline's author (an AI model) in one pass and has **never been read by a native Hindi
speaker**. A wrong spelling or an unnatural pair would repeat across thousands of clips, so **no file may be used for the full run until
a native speaker has checked it and the sign-off table below is filled in** (name, date, what was checked, what was changed).
Edits go in the file, the version in `VERSION` changes, and `config/lexicon_fingerprints.json` gets a new line (a test enforces it).

| File | What to check | Reviewer | Date | Status |
|---|---|---|---|---|
| names_first.txt | Spellings are standard and common; the region and gender tags are right; no name is rare, odd or a surname used as a first name | | | unreviewed |
| names_surname.txt | Spellings; region tags; nothing that is a caste label, a title or a slur; the spread across communities looks fair | | | unreviewed |
| places.txt | Spellings of towns; the state and region tags; landmark phrases sound natural | | | unreviewed |
| orgs.txt | Government bodies are real and correctly named; invented companies sound realistic and do not clearly match a real company | | | unreviewed |
| products.txt | Names are natural for the domain; no real brand or model names | | | unreviewed |
| english_words.txt | Each Devanagari spelling is the one people expect; the convention (z with a nukta, f without, o as ऑ) is acceptable; words missing from the list that speakers use often | | | unreviewed |
| decisive_verb_pairs.yaml | Each pair really flips the meaning; the stems match the verb forms that appear at the end of a sentence without matching unrelated words; the domains fit | | | unreviewed |
| real_brand_blocklist.txt | Add any real brand that an invented name could resemble | | | unreviewed |
| other_language_markers.txt | Starter list only: add more tell-tale words of Bhojpuri, Marathi, Rajasthani, Haryanvi, Punjabi; remove any word standard Hindi also uses | | | unreviewed |
| banned_terms.txt | **Empty.** A native speaker must fill it with abusive, slur and hateful terms; until then the safety check protects nothing | | | EMPTY |

Known open points: the nukta convention for English words; whether region-tagged places outside the Hindi belt need a reason in the
script (a migrant or travelling speaker); stems matched as substrings may over-match (for example `मिल`, `बढ़`).
