"""Compare the manual-transcripts taxonomy with what the SDG scenario bank covers. Read-only, no model, no network. Written 31 Oct 2026.

Usage: python scripts/compare_with_manual_taxonomy.py [bank_dir] [resources_dir]    (defaults: data/scenarios/v3, data/resources)

How it measures: each manual domain, situation type and occupation is given a list of English keywords (written here, for the card texts, which are English);
a card COVERS an item when its title, setting, scenario, tensions, entity descriptions or role names contain a keyword. This is a rough lexical signal, not
a judgement of quality: a low count means 'look here', a high count does not prove the cards are good. The keyword lists are this script's own and can be edited.
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
bank_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / "data/scenarios/v3"
cards = [json.loads(line) for f in sorted(bank_dir.glob("*.jsonl")) for line in f.read_text(encoding="utf-8").splitlines() if line.strip()]


def text(c):
    ppl = " ".join(f"{p.get('role', '')} {p.get('description', '')}" for p in c.get("people", []))
    ent = " ".join(e.get("description", "") for e in c.get("entities", []))
    return " ".join([c.get("title", ""), c.get("setting", ""), c.get("scenario", ""), " ".join(c.get("tensions", [])), ent, ppl]).lower()


T = {c["scenario_id"]: text(c) for c in cards}
DOM = {  # manual domain -> keywords
    "banking_payments": "bank account|upi|debit card|credit card|kyc|net banking|atm|passbook|wrong transfer|neft|imps",
    "loans_credit": "loan|emi|gold loan|credit score|collection agent|moneylender|interest rate|overdue instalment|nbfc",
    "insurance": "insurance|policy|claim|premium|renewal|cashless",
    "investments_tax": "mutual fund|sip\\b|itr|income tax|gst|demat|share market|stock|tds|tax return|fixed deposit|ppf|nps",
    "telecom_broadband": "recharge|sim|data pack|broadband|network|tower|postpaid|prepaid|wifi|router|mobile plan|roaming",
    "ecommerce_delivery": "order|return|refund|cash on delivery|cod|delivery|online shopping|exchange",
    "courier_logistics": "parcel|courier|pickup|freight|shipment|consignment|tracking|lorry|transport",
    "healthcare_appointments": "doctor|clinic|hospital|lab|pharmacy|appointment|medicine|test report|opd|ambulance",
    "government_services": "aadhaar|ration|pension|scholarship|certificate|passport|panchayat|tehsil|e-seva|csc|birth certificate|voter|subsidy",
    "utilities_bills": "electricity|water bill|gas|cylinder|dth|property tax|meter|power cut|bill",
    "travel_transport": "train|bus|flight|cab|hotel|ticket|pnr|railway|taxi|booking",
    "real_estate_rentals": "rent|deposit|broker|registry|possession|landlord|tenant|flat|plot|lease",
    "education_fees": "admission|fee|exam|scholarship|coaching|school|college|tuition|result|marksheet",
    "employment_gig": "job|salary|provident fund|epf|delivery partner|gig|offer letter|payslip|recruit|interview|wages|contractor",
    "agri_livestock": "mandi|fertili|seed|crop|kisan|pm-kisan|cattle|vet|tractor|farm|harvest|milk",
    "legal_police_fraud": "fir|police|cyber|fraud|consumer court|lawyer|legal notice|complaint|scam|cheat",
    "automotive": "car|bike|scooter|vehicle|service centre|mechanic|registration|challan|puncture|engine|licence",
    "home_services": "plumber|electrician|carpenter|repair|ac service|appliance|warranty|painter|technician|geyser|washing machine",
    "food_dining": "restaurant|food|order|catering|canteen|tiffin|bakery|dhaba|table booking",
    "events_entertainment": "movie|cinema|concert|show|event|ticket|theatre|dj|tickets",
    "weddings_family": "wedding|shaadi|marriage hall|caterer|baraat|venue|engagement|function|reception",
    "local_trade": "shop|wholesale|stock|kirana|billing|credit|supplier|trader|godown|retail",
    "tech_devices": "phone|laptop|app|internet|screen|repair|software|charger|computer|update",
    "religion_pilgrimage": "temple|pilgrim|yatra|donation|festival|puja|darshan|dargah|gurdwara|church|mosque",
    "sports_fitness": "gym|match|cricket|membership|equipment|sports|football|trainer|tournament|yoga",
    "personal_services": "salon|tailor|beauty|barber|boutique|parlour|stitching|haircut|laundry",
    "immigration_remittance": "visa|remittance|abroad|gulf|nri|money transfer|foreign|work permit|dubai|saudi|overseas|western union",
    "media_information": "subscription|newspaper|channel|news|helpline|ott|magazine|radio|broadcast|dth",
    "civic_community": "municipal|ward|ngo|drain|garbage|streetlight|resident welfare|rwa|corporator|pothole|sewage|neighbour",
}
SIT = {  # manual situation type -> keywords
    "report_problem": "not working|failed|error|stopped|outage|broken|fault|no signal|stuck",
    "request_or_book": "book|appointment|enquire|inquire|apply|request|reserve|ask for",
    "dispute_charge": "refund|charged twice|dispute|overcharg|deducted|extra charge|wrong charge|reversal|chargeback",
    "follow_up": "follow up|follow-up|status|still not|third time|pending|no update|again called|reminder",
    "give_details": "verify|verification|kyc|details|documents|proof|confirm identity|otp",
    "negotiate": "negotiat|bargain|discount|haggle|price|waive|settle|instalment plan|extension",
    "correct_mistake": "wrong number|mistake|corrected|wrongly|typo|misspell|error in|correct the|by mistake",
    "cancel_or_change": "cancel|reschedule|postpone|change the|switch|transfer the|modify|withdraw",
    "inform": "inform|tell|announce|notify|let .* know|message|update the",
    "ask_eligibility": "eligib|qualif|conditions|rules|criteria|allowed|entitled|can i apply|who can",
    "accept_or_refuse": "offer|refuse|accept|decline|reject|agree|not agree|turn down",
    "urgent_request": "urgent|emergency|tonight|immediately|deadline|today only|before morning|asap|last date|by evening",
}
OCC = {  # manual occupation -> keywords (matched on role names and descriptions)
    "salaried": "employee|clerk|office|manager|teacher|nurse|salaried|staff|accountant|engineer|officer",
    "shop_or_small_business": "shopkeeper|shop owner|kirana|trader|vendor|owner|stall|hawker|dealer|business",
    "farmer_or_farm_worker": "farmer|kisan|farm|cultivator|dairy|shepherd|labourer on|agricultur",
    "student": "student|pupil|scholar|candidate|trainee",
    "homemaker": "homemaker|housewife|mother|wife|grandmother|daughter-in-law|home maker",
    "retired": "retired|pensioner|senior citizen|elderly|grandfather|old man|old woman",
    "gig_or_daily_wage": "delivery (partner|boy|rider)|driver|gig|daily wage|labourer|rickshaw|helper|worker|mason|cook|maid",
    "professional": "doctor|lawyer|advocate|ca\\b|chartered|architect|consultant|pharmacist|dentist",
    "migrant_or_abroad_worker": "migrant|abroad|gulf|overseas|emigrat|dubai|saudi|nri|outstation worker|working in (mumbai|delhi|surat|gujarat)",
}


def cover(table, which=None):
    out = {}
    for name, pat in table.items():
        rx = re.compile(pat)
        ids = [sid for sid, t in T.items() if rx.search(t)]
        out[name] = ids
    return out


n = len(cards)
print(f"bank: {bank_dir.name}, {n} cards\n")
dc = cover(DOM)
by_dom = Counter(c["domain"] for c in cards)
print("== A. the 29 manual domains: cards in the bank that touch the domain's topics (any domain), and where they sit")
print(f"{'manual domain':26}{'cards':>6}{'share':>7}  top SDG domains holding them")
rows = []
for d, ids in dc.items():
    where = Counter(next(c["domain"] for c in cards if c["scenario_id"] == sid) for sid in ids)
    rows.append((len(ids), d, where.most_common(3)))
for k, d, w in sorted(rows):
    print(f"{d:26}{k:>6}{k / n:>7.1%}  {', '.join(f'{x} {y}' for x, y in w)}")

STRICT = {  # narrower keywords, matched on TITLE + SETTING only: the card is about the topic, not merely mentioning a word
    "investments_tax": "mutual fund|\\bsip\\b|\\bitr\\b|income tax|gst return|gstin|demat|share market|stock market|\\btds\\b|tax return|fixed deposit|\\bppf\\b|\\bnps\\b|trading",
    "events_entertainment": "movie|cinema|concert|theatre|multiplex|live show|\\bdj\\b|ticket for the|event ticket|\\bmatch ticket",
    "weddings_family": "wedding|shaadi|marriage hall|baraat|engagement|reception|bride|groom|\\bhaldi\\b",
    "home_services": "plumber|electrician|carpenter|ac service|painter|geyser|appliance|technician|\\bfan repair|washing machine|urban company",
    "personal_services": "salon|tailor|beauty|barber|boutique|stitching|haircut|laundry|parlour",
    "immigration_remittance": "visa|remittance|gulf|\\bnri\\b|work permit|dubai|saudi|overseas|abroad|western union|foreign|emigra",
    "civic_community": "municipal|ward office|\\bngo\\b|drain|garbage|streetlight|resident welfare|\\brwa\\b|corporator|pothole|sewage|sanitation",
    "employment_gig": "provident fund|\\bepf\\b|delivery partner|\\bgig\\b|offer letter|payslip|recruit|interview|joining|appointment letter|\\buan\\b|wages|salary",
    "real_estate_rentals": "rent|landlord|tenant|lease|broker|security deposit|registry|possession|builder|flat purchase",
    "utilities_bills": "electricity|water bill|gas|cylinder|\\bdth\\b|property tax|meter|power cut|bill",
    "legal_police_fraud": "\\bfir\\b|police|cyber|fraud|consumer court|lawyer|legal notice|scam|cheat",
    "religion_pilgrimage": "temple|pilgrim|yatra|donation|festival|puja|darshan|dargah|gurdwara|church|mosque",
    "loans_credit": "loan|\\bemi\\b|credit score|moneylender|instalment|nbfc|collection",
    "agri_livestock": "mandi|fertili|seed|crop|kisan|cattle|\\bvet\\b|tractor|harvest|dairy",
}
T2 = {c["scenario_id"]: (c.get("title", "") + " " + c.get("setting", "")).lower() for c in cards}
print("\n== A2. stricter: cards whose TITLE or SETTING names the topic (the card is about it), for the domains the loose count could inflate")
print(f"{'manual domain':26}{'cards':>6}{'share':>7}  SDG domains holding them")
strict_hits = {}
rows = []
for d, pat in STRICT.items():
    rx = re.compile(pat)
    ids = [sid for sid, tt in T2.items() if rx.search(tt)]
    strict_hits[d] = len(ids)
    where = Counter(next(c["domain"] for c in cards if c["scenario_id"] == sid) for sid in ids)
    rows.append((len(ids), d, where.most_common(3)))
for k, d, w in sorted(rows):
    print(f"{d:26}{k:>6}{k / n:>7.1%}  {', '.join(f'{x} {y}' for x, y in w)}")

sc = cover(SIT)
print("\n== B. the 12 manual situation types: cards whose scenario touches them")
for s, ids in sorted(sc.items(), key=lambda x: len(x[1])):
    print(f"{s:20}{len(ids):>6}{len(ids) / n:>7.1%}")
oc = {}
for name, pat in OCC.items():
    rx = re.compile(pat)
    ids = []
    for c in cards:
        roles = " ".join(f"{p.get('role', '')} {p.get('description', '')}" for p in c.get("people", [])).lower()
        if rx.search(roles):
            ids.append(c["scenario_id"])
    oc[name] = ids
print("\n== C. the 9 manual occupations: cards with a person whose role or description matches")
for o, ids in sorted(oc.items(), key=lambda x: len(x[1])):
    print(f"{o:26}{len(ids):>6}{len(ids) / n:>7.1%}")
json.dump({"strict_hits": strict_hits, "domain_hits": {k: len(v) for k, v in dc.items()}, "situation_hits": {k: len(v) for k, v in sc.items()}, "occupation_hits": {k: len(v) for k, v in oc.items()}, "cards": n},
          open("/tmp/taxonomy_gap_counts.json", "w"), indent=1)
