from src.rag_core.generation import GeminiGenerator, EVIDENCE_INSUFFICIENT
from src.rag_core.pipeline import AnswerStatement, Citation


def _stmt():
    return AnswerStatement(text="A license is required.", marker="[1]", chunk_id="c1", start_offset=0, end_offset=22)


def _cit():
    return Citation(marker="[1]", chunk_id="c1", source="satcom-ngp.pdf", article=None, section="4.2", heading="4.2", start_page=1, end_page=1, start_offset=0, end_offset=22, quote="A license is required.", distance=0.1)


class FakeChunk:
    def __init__(self, text):
        self.text = text


class FakeResponse:
    def __init__(self, chunks):
        self._chunks = chunks
        self.usage_metadata = type("U", (), {"prompt_token_count": 1, "candidates_token_count": 2, "total_token_count": 3})()
    def __iter__(self):
        return iter(self._chunks)


class FakeModel:
    def __init__(self, chunks=None, exc=None):
        self._chunks = chunks or []
        self._exc = exc
    def generate_content(self, prompt, stream=False):
        if self._exc:
            raise self._exc
        assert stream is True
        return FakeResponse(self._chunks)


def test_generate_stream_yields_deltas_and_validated_result(monkeypatch):
    gen = GeminiGenerator(model="gemini-test")
    monkeypatch.setattr(gen, "_configure", lambda: None)
    import google.generativeai as genai
    monkeypatch.setattr(genai, "GenerativeModel", lambda *a, **k: FakeModel([FakeChunk('{"sentences":[{"text":"A license is required."'), FakeChunk(',"sources":[1]}]}')]))

    events = list(gen.generate_stream("Is license required?", [_stmt()], [_cit()], evidence_sufficient=True))
    deltas = [e for e in events if e["type"] == "delta"]
    results = [e for e in events if e["type"] == "result"]
    assert deltas  # incremental tokens
    assert len(results) == 1
    ans = results[0]["answer"]
    assert ans.status == "answered"
    assert ans.citations[0].section == "4.2"
    assert ans.metadata.get("streamed") is True


def test_generate_stream_failure_returns_generation_error(monkeypatch):
    gen = GeminiGenerator(model="gemini-test")
    monkeypatch.setattr(gen, "_configure", lambda: None)
    import google.generativeai as genai
    monkeypatch.setattr(genai, "GenerativeModel", lambda *a, **k: FakeModel(exc=TimeoutError("timeout")))

    events = list(gen.generate_stream("q", [_stmt()], [_cit()], evidence_sufficient=True))
    results = [e for e in events if e["type"] == "result"]
    assert results[-1]["answer"].status == "generation_error"
    assert "TimeoutError" in " ".join(results[-1]["answer"].errors)


def test_generate_stream_insufficient_evidence_abstains_without_model(monkeypatch):
    gen = GeminiGenerator(model="gemini-test")
    called = {"n": 0}
    monkeypatch.setattr(gen, "_configure", lambda: called.__setitem__("n", called["n"]+1))
    events = list(gen.generate_stream("q", [_stmt()], [_cit()], evidence_sufficient=False, insufficiency_reason=EVIDENCE_INSUFFICIENT))
    assert called["n"] == 0
    assert events[-1]["answer"].status == "model_abstained"
