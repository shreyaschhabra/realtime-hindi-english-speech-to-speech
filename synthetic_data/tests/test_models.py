import pytest
from pydantic import ValidationError

from sdg.models import (
    AgeBand,
    AnnotatedTranscript, Brief, BriefEntity, CanonicalValue, CheckOutcome,
    DigitStyle, DisfluencyBudget, DisfluencySegment, DisfluencyType, EntitySegment,
    ConditionSpec, Comparator, ConsequentAction, CorrectionKind, EntitySlot, GenerationSpec, Gender, HardCaseSpec, HardCaseType,
    CheckName, CheckStatus, ConditionSegment, Mode, SimilarityResult, NegatedAction, NegationSegment, NegationSpec, PauseSegment, Position, Register, RepairSegment, ScenarioCard,
    Sentence, SlotPlan, SlotType, SpeakerProfile, TextSegment,
)

HASH = "a" * 64
COND = ConditionSpec(relation="if_then", comparator=Comparator.BY, antecedent_polarity="not_met",
                     consequent=ConsequentAction.WILL_CANCEL)


def amount(value="18500", surface="अठारह हज़ार पाँच सौ"):
    return CanonicalValue(type=SlotType.AMOUNT_INR, value=value, surface=surface)


def make_spec(**over) -> GenerationSpec:
    slot = EntitySlot(slot_id="amount_1", value=amount(), source_description="the amount sent")
    base = dict(
        script_id="financial_services-001-07", scenario_id="financial_services-001",
        scenario_set_version="scen-v1", domain="financial_services",
        brief=Brief(speaker_role="accountant", listener_role="recipient", moment="calling", goal="get money back",
                    entities=(BriefEntity(type=SlotType.AMOUNT_INR, source="the amount sent"),),
                    hard_case_target=SlotType.AMOUNT_INR),
        profile=SpeakerProfile(gender=Gender.FEMALE, age_band=AgeBand.ADULT, speech_register=Register.FORMAL),
        mode=Mode.ALREADY_TALKING, duration_band="medium", word_target=60, slots=(slot,),
        hard_case=HardCaseSpec(type=HardCaseType.SELF_CORRECTION_ENTITY, target_slot_id="amount_1",
                               wrong=amount("15800", "पंद्रह हज़ार आठ सौ"), correction_kind=CorrectionKind.NEARBY_NUMBER,
                               edit_term="सॉरी", position=Position.EARLY),
        digit_style=DigitStyle.ENGLISH_NAMES,
        disfluency_budget=DisfluencyBudget(count=2, allowed=(DisfluencyType.FILLED_PAUSE, DisfluencyType.FALSE_START)),
        seed="plan-v0:financial_services-001-07", config_fingerprint=HASH, planner_version="planner-v0",
    )
    base.update(over)
    return GenerationSpec(**base)


def test_spec_json_roundtrip_and_stable_fingerprint():
    spec = make_spec()
    again = GenerationSpec.from_json(spec.to_json())
    assert again == spec
    assert again.content_hash() == spec.content_hash()
    assert make_spec(word_target=61).content_hash() != spec.content_hash()


def test_spec_is_frozen():
    with pytest.raises(ValidationError):
        make_spec().word_target = 5  # type: ignore[misc]


def test_unknown_field_rejected():
    with pytest.raises(ValidationError):
        Brief.model_validate({"speaker_role": "a", "listener_role": "b", "moment": "c", "goal": "d",
                              "entities": [{"type": "date", "source": "x"}], "extra": 1})


def test_invalid_entity_type_rejected():
    with pytest.raises(ValidationError):
        CanonicalValue(type="aadhaar", value="1", surface="x")  # type: ignore[arg-type]


def test_spec_rejects_unknown_hard_case_target_and_type_mismatch():
    with pytest.raises(ValidationError, match="not a slot"):
        make_spec(hard_case=HardCaseSpec(type=HardCaseType.CONDITION, target_slot_id="nope", condition=COND))
    with pytest.raises(ValidationError, match="type differs"):
        make_spec(hard_case=HardCaseSpec(
            type=HardCaseType.SELF_CORRECTION_ENTITY, target_slot_id="amount_1", correction_kind=CorrectionKind.NEARBY_NUMBER,
            wrong=CanonicalValue(type=SlotType.DATE, value="12", surface="बारह तारीख")))


def test_spec_rejects_non_repairable_target():
    name = EntitySlot(slot_id="name_1", source_description="payer",
                      value=CanonicalValue(type=SlotType.PERSON_NAME, value="Ravi", surface="रवि"))
    with pytest.raises(ValidationError, match="cannot take"):
        make_spec(slots=(name,), hard_case=HardCaseSpec(type=HardCaseType.CONDITION, target_slot_id="name_1", condition=COND))


@pytest.mark.parametrize("kwargs", [
    dict(type=HardCaseType.NONE, edit_term="x"),
    dict(type=HardCaseType.SELF_CORRECTION_ENTITY, target_slot_id="a"),
    dict(type=HardCaseType.NEGATION),
    dict(type=HardCaseType.CONDITION),
    dict(type=HardCaseType.CONDITION, target_slot_id="a", condition=COND, edit_term="x"),
    dict(type=HardCaseType.NEGATION, target_slot_id="a", negation=NegationSpec(
        action=NegatedAction.PAID, object_slot_id="b", polarity="negated")),
])
def test_hard_case_field_rules(kwargs):
    with pytest.raises(ValidationError):
        HardCaseSpec(**kwargs)


def test_disfluency_budget_rules():
    with pytest.raises(ValidationError, match="min_count"):
        DisfluencyBudget(min_count=2, count=1, allowed=(DisfluencyType.FILLED_PAUSE,))
    with pytest.raises(ValidationError):
        DisfluencyBudget(count=1, allowed=())
    with pytest.raises(ValidationError):
        DisfluencyBudget(count=1, allowed=(DisfluencyType.FILLED_PAUSE, DisfluencyType.FILLED_PAUSE))
    assert DisfluencyType.FALSE_START.group == "B" and DisfluencyType.FILLED_PAUSE.group == "A"


def test_scenario_id_must_match_domain():
    with pytest.raises(ValidationError):
        ScenarioCard(scenario_id="telecom-001", domain="education", title="t", setting="s", scenario="x",
                     people=[{"role": "a", "description": "b"}], entities=[{"type": "date", "description": "d"}])


# ---- transcript ----------------------------------------------------------- #

def repair(**over):
    base = dict(
        reparandum=(EntitySegment(slot_id="amount_1", t="पंद्रह हज़ार आठ सौ", variant="wrong"),),
        edit="सॉरी",
        repair=(EntitySegment(slot_id="amount_1", t="अठारह हज़ार पाँच सौ"),),
    )
    base.update(over)
    return RepairSegment(**base)


def make_transcript() -> AnnotatedTranscript:
    return AnnotatedTranscript(
        sentences=(Sentence(segments=(
            TextSegment(t="जी मैं वही बात कर रही थी"),
            DisfluencySegment(type=DisfluencyType.FILLED_PAUSE, t="अ"),
            PauseSegment(duration_ms=300),
            repair(),
            TextSegment(t="जो गलती से चले गए।"),
        )),),
        speaker_gender_used=Gender.FEMALE, mode_used=Mode.ALREADY_TALKING,
    )


def test_transcript_roundtrip_preserves_segment_kinds():
    t = make_transcript()
    back = AnnotatedTranscript.model_validate_json(t.model_dump_json())
    assert back == t
    kinds = [type(s).__name__ for s in back.sentences[0].segments]
    assert kinds == ["TextSegment", "DisfluencySegment", "PauseSegment", "RepairSegment", "TextSegment"]


def test_repair_structure_wrong_edit_correct():
    r = make_transcript().sentences[0].segments[3]
    assert isinstance(r, RepairSegment)
    assert r.reparandum[0].variant == "wrong" and r.edit == "सॉरी" and r.repair[0].variant == "correct"


def test_repair_variant_rules_and_non_empty_parts():
    with pytest.raises(ValidationError, match="reparandum"):
        repair(reparandum=(EntitySegment(slot_id="a", t="x", variant="correct"),))
    with pytest.raises(ValidationError, match="repair"):
        repair(repair=(EntitySegment(slot_id="a", t="x", variant="wrong"),))
    with pytest.raises(ValidationError):
        repair(reparandum=())
    assert repair(edit=None).edit is None  # editing term is optional


def test_iter_segments_reaches_inside_repairs():
    slot_ids = [s.slot_id for s in make_transcript().iter_segments() if isinstance(s, EntitySegment)]
    assert slot_ids == ["amount_1", "amount_1"]


def test_negation_and_condition_tags_roundtrip_and_keep_their_entities():
    claim = NegationSegment(
        polarity="negated", object_slot_id="amount_1",
        segments=(TextSegment(t="मैंने"), EntitySegment(slot_id="amount_1", t="अठारह हज़ार पाँच सौ रुपये"), TextSegment(t="नहीं भेजे")),
    )
    cond = ConditionSegment(
        relation="if_then", target_slot_id="date_1",
        antecedent=(TextSegment(t="अगर"), EntitySegment(slot_id="date_1", t="पंद्रह तारीख"), TextSegment(t="तक नहीं आया")),
        consequent=(TextSegment(t="तो मैं रद्द कर दूँगी"),),
    )
    transcript = AnnotatedTranscript(
        sentences=(Sentence(segments=(claim, cond)),),
        speaker_gender_used=Gender.FEMALE, mode_used=Mode.COMPLAINT,
    )
    back = AnnotatedTranscript.model_validate_json(transcript.model_dump_json())
    assert back == transcript
    kinds = [type(s).__name__ for s in back.sentences[0].segments]
    assert kinds == ["NegationSegment", "ConditionSegment"]
    slot_ids = [s.slot_id for s in back.iter_segments() if isinstance(s, EntitySegment)]
    assert slot_ids == ["amount_1", "date_1"]


def test_negation_and_condition_require_the_target_entity_inside():
    with pytest.raises(ValidationError, match="object_slot_id"):
        NegationSegment(polarity="negated", object_slot_id="amount_1", segments=(TextSegment(t="नहीं भेजे"),))
    with pytest.raises(ValidationError, match="target_slot_id"):
        ConditionSegment(
            relation="if_then", target_slot_id="date_1",
            antecedent=(TextSegment(t="अगर नहीं आया"),),
            consequent=(TextSegment(t="तो रद्द"),),
        )


def test_invalid_segment_kind_and_disfluency_type():
    with pytest.raises(ValidationError):
        Sentence.model_validate({"segments": [{"kind": "emoji", "t": "x"}]})
    with pytest.raises(ValidationError):
        Sentence.model_validate({"segments": [{"kind": "disfluency", "type": "cough", "t": "x"}]})
    with pytest.raises(ValidationError):  # silent pause / self-correction use their own kinds
        DisfluencySegment(type=DisfluencyType.SILENT_PAUSE, t="x")
    with pytest.raises(ValidationError):
        DisfluencySegment(type=DisfluencyType.SELF_CORRECTION, t="x")
    with pytest.raises(ValidationError):  # nested repairs are not allowed
        repair(repair=(repair(),))
    with pytest.raises(ValidationError):
        TextSegment(t="")
    with pytest.raises(ValidationError):
        PauseSegment(duration_ms=0)
    with pytest.raises(ValidationError):
        Sentence.model_validate({"segments": [{"kind": "delivery", "tag": "[scared]"}]})
    with pytest.raises(ValidationError):
        Sentence.model_validate({"segments": [{"kind": "delivery", "tag": "[robotic]"}]})
    with pytest.raises(ValidationError):
        TextSegment(t="[sigh] पैसे भेज दीजिए।")


# ---- validation results --------------------------------------------------- #

def outcome(name, status=CheckStatus.PASS, detail=""):
    return CheckOutcome(name=name, status=status, detail=detail)


def test_check_outcomes_need_a_reason_unless_they_pass():
    assert outcome(CheckName.SCHEMA).passed
    for status in (CheckStatus.FAIL, CheckStatus.REVIEW):
        with pytest.raises(ValidationError, match="say why"):
            outcome(CheckName.SCHEMA, status)
    with pytest.raises(ValidationError):
        CheckOutcome(name="made_up_check", status=CheckStatus.PASS)  # type: ignore[arg-type]


def test_similarity_result_rules():
    rec = SimilarityResult(scope="script", model="bge-m3", mode="record_only", max_cosine=0.99, nearest_id="a-001-01")
    assert not rec.blocks  # record-only never blocks
    enforce = dict(scope="script", model="bge-m3", mode="enforce", threshold=0.8, threshold_version="cal-v1")
    assert SimilarityResult(**enforce, max_cosine=0.8, nearest_id="x").blocks  # at the cutoff counts
    assert not SimilarityResult(**enforce, max_cosine=0.79, nearest_id="x").blocks
    assert not SimilarityResult(**enforce).blocks  # nothing accepted yet
    with pytest.raises(ValidationError, match="set together"):
        SimilarityResult(scope="brief", model="m", mode="record_only", max_cosine=0.5)
    with pytest.raises(ValidationError, match="calibrated"):
        SimilarityResult(scope="brief", model="m", mode="enforce", max_cosine=0.5, nearest_id="x")
    with pytest.raises(ValidationError):
        SimilarityResult(scope="brief", model="m", mode="record_only", max_cosine=1.5, nearest_id="x")


def slot_plan(**over) -> SlotPlan:
    base = dict(slot_id="telecom-001-01", scenario_id="telecom-001", domain="telecom",
                profile=SpeakerProfile(gender=Gender.MALE, age_band=AgeBand.ADULT, speech_register=Register.CASUAL),
                mode=Mode.STRAIGHT, duration_band="d05_10", target_s=7.5, hard_case_type=HardCaseType.NONE,
                digit_style=DigitStyle.GROUPED, entity_count_range=(2, 3), seed="plan:telecom-001-01")
    base.update(over)
    return SlotPlan(**base)


def test_slot_plan_records_every_dealt_axis():
    plan = slot_plan(hard_case_type=HardCaseType.NEGATION, position=Position.LATE)
    assert (plan.digit_style, plan.position) == (DigitStyle.GROUPED, Position.LATE)
    assert SlotPlan.model_validate_json(plan.model_dump_json()) == plan
    with pytest.raises(ValidationError):
        slot_plan(digit_style=None)
    with pytest.raises(ValidationError):
        slot_plan(target_s=None)
    with pytest.raises(ValidationError):
        slot_plan(target_s=61)  # PS clip limit


@pytest.mark.parametrize("differs_in,half,kind", [
    ("negation", "a", HardCaseType.NEGATION), ("negation", "b", HardCaseType.NEGATION),
    ("self_correction", "a", HardCaseType.SELF_CORRECTION_ENTITY), ("self_correction", "b", HardCaseType.NONE),
    ("condition", "a", HardCaseType.CONDITION), ("condition", "b", HardCaseType.CONDITION),
])
def test_slot_plan_minimal_pair_halves(differs_in, half, kind):
    plan = slot_plan(variant_group_id="vg-1", pair_differs_in=differs_in, pair_half=half, hard_case_type=kind)
    assert plan.pair_half == half
    wrong = HardCaseType.NONE if kind is not HardCaseType.NONE else HardCaseType.NEGATION
    with pytest.raises(ValidationError, match="pair has hard_case_type"):
        slot_plan(variant_group_id="vg-1", pair_differs_in=differs_in, pair_half=half, hard_case_type=wrong)


def test_slot_plan_pair_fields_go_together():
    for partial in ({"variant_group_id": "vg-1"}, {"pair_differs_in": "negation"},
                    {"variant_group_id": "vg-1", "pair_half": "a"}):
        with pytest.raises(ValidationError, match="set together"):
            slot_plan(**partial)
