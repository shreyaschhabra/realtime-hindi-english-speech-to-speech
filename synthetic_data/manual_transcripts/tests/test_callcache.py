import threading

import pytest

from recpipe.callcache import ArchiveError, CachingLLM, CallArchive, LLMRequest, LLMResponse


class Fake:
    def __init__(self):
        self.calls = 0

    def complete(self, request):
        self.calls += 1
        return LLMResponse(text=f"answer {self.calls}", meta={"tokens": 7})


def req(text="नमस्ते", **params):
    return LLMRequest(model="m1", messages=({"role": "user", "content": text},), params=params, purpose="test")


def test_a_repeated_request_is_answered_from_the_archive(tmp_path):
    client = Fake()
    llm = CachingLLM(client, CallArchive(tmp_path / "calls.jsonl"))
    first = llm.complete(req())
    second = llm.complete(req())
    assert first == second and client.calls == 1 and (llm.hits, llm.misses) == (1, 1)


def test_the_archive_survives_a_restart(tmp_path):
    path = tmp_path / "calls.jsonl"
    CachingLLM(Fake(), CallArchive(path)).complete(req())
    again = Fake()
    llm = CachingLLM(again, CallArchive(path))
    assert llm.complete(req()).text == "answer 1" and again.calls == 0


def test_any_change_to_model_messages_or_params_is_a_new_entry(tmp_path):
    llm = CachingLLM(Fake(), CallArchive(tmp_path / "calls.jsonl"))
    llm.complete(req())
    llm.complete(req("other"))
    llm.complete(req(temperature=0.5))
    llm.complete(LLMRequest(model="m2", messages=req().messages))
    assert llm.misses == 4 and llm.hits == 0


def test_the_purpose_label_is_not_part_of_the_key():
    a = LLMRequest(model="m", messages=({"role": "user", "content": "x"},), purpose="one")
    b = LLMRequest(model="m", messages=({"role": "user", "content": "x"},), purpose="two")
    assert a.key() == b.key()


def test_hindi_text_is_stored_unescaped_and_one_line_per_call(tmp_path):
    path = tmp_path / "calls.jsonl"
    CachingLLM(Fake(), CallArchive(path)).complete(req("खाता बंद"))
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1 and "खाता बंद" in lines[0]


def test_the_first_answer_wins(tmp_path):
    archive = CallArchive(tmp_path / "calls.jsonl")
    archive.put(req(), LLMResponse(text="first"))
    archive.put(req(), LLMResponse(text="second"))
    assert archive.get(req()).text == "first" and len(archive) == 1
    assert len((tmp_path / "calls.jsonl").read_text(encoding="utf-8").splitlines()) == 1


def test_a_damaged_line_is_an_error_with_its_line_number(tmp_path):
    path = tmp_path / "calls.jsonl"
    path.write_text('{"key": "a", "text": "ok"}\n{not json\n', encoding="utf-8")
    with pytest.raises(ArchiveError, match=r":2:"):
        CallArchive(path)


def test_threads_can_write_without_losing_or_duplicating_entries(tmp_path):
    archive = CallArchive(tmp_path / "calls.jsonl")
    llm = CachingLLM(Fake(), archive)

    def work(n):
        for i in range(20):
            llm.complete(req(f"q{i}"))

    threads = [threading.Thread(target=work, args=(n,)) for n in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(archive) == 20
    assert len((tmp_path / "calls.jsonl").read_text(encoding="utf-8").splitlines()) == 20
