"""Mocked tests for local RAG behavior. These tests do not call Gemini."""

import json
import sys
import types as pytypes
from pathlib import Path
from unittest.mock import Mock

import pytest
from google import genai
from google.genai import errors, types

import main
from api_errors import describe_failure
from assistant import DocumentAssistant, GroundedAnswer, NOT_FOUND, build_context
from documents import DocumentError, chunk_text, extract_text
from embeddings import RagError, embed_text
from ingest import ingest_paths
from retrieval import RetrievedChunk, Retriever, cosine_similarity
from vector_store import VectorStore


def test_load_txt_and_reject_unsupported_and_empty_files(tmp_path):
    txt = tmp_path / "notes.txt"
    txt.write_text("Alpha\n\nBeta", encoding="utf-8")
    assert extract_text(txt) == "Alpha\nBeta"
    empty = tmp_path / "empty.txt"
    empty.write_text("  \n", encoding="utf-8")
    with pytest.raises(DocumentError, match="no extractable text"):
        extract_text(empty)
    unknown = tmp_path / "data.csv"
    unknown.write_text("x", encoding="utf-8")
    with pytest.raises(DocumentError, match="Only .txt and .pdf"):
        extract_text(unknown)


def test_load_pdf_with_mocked_pypdf(tmp_path, monkeypatch):
    pdf = tmp_path / "manual.pdf"
    pdf.write_bytes(b"synthetic mocked pdf")

    class FakeReader:
        def __init__(self, path, strict):
            assert path == str(pdf)
            assert strict is False
            self.pages = [pytypes.SimpleNamespace(extract_text=lambda: "Page one"), pytypes.SimpleNamespace(extract_text=lambda: "Page two")]

    module = pytypes.ModuleType("pypdf")
    module.PdfReader = FakeReader
    monkeypatch.setitem(sys.modules, "pypdf", module)
    assert extract_text(pdf) == "Page one\nPage two"


def test_chunking_has_expected_overlap_and_numbers():
    chunks = chunk_text("guide.txt", " ".join(f"w{i}" for i in range(10)), size=6, overlap=2)
    assert [chunk.number for chunk in chunks] == [1, 2]
    assert chunks[0].text.endswith("w5")
    assert chunks[1].text.startswith("w4 w5")


def test_embedding_api_is_called_and_validated():
    client = Mock()
    client.models.embed_content.return_value.embeddings = [pytypes.SimpleNamespace(values=[0.25, 0.5])]
    assert embed_text(client, "some text", query=True) == [0.25, 0.5]
    call = client.models.embed_content.call_args.kwargs
    assert call["model"] == "gemini-embedding-2"
    assert call["contents"].startswith("task: question answering | query: ")
    client.models.embed_content.return_value.embeddings = []
    with pytest.raises(RagError, match="empty embedding"):
        embed_text(client, "some text")


def test_cosine_similarity():
    assert cosine_similarity([1.0, 0.0], [2.0, 0.0]) == pytest.approx(1.0)
    assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)
    with pytest.raises(RagError, match="dimensions"):
        cosine_similarity([1.0], [1.0, 0.0])


def test_store_and_retrieve_relevant_chunk(tmp_path):
    store = VectorStore(tmp_path / "index.sqlite3")
    from documents import TextChunk

    store.replace_document("robotics.txt", "digest", [(TextChunk("robotics.txt", 1, "robot class on Tuesday"), [1.0, 0.0]), (TextChunk("robotics.txt", 2, "garden on Saturday"), [0.0, 1.0])])
    client = Mock()
    client.models.embed_content.return_value.embeddings = [pytypes.SimpleNamespace(values=[0.9, 0.1])]
    found = Retriever(client, store).search("robotics class", threshold=0.5)
    assert len(found) == 1
    assert found[0].source == "robotics.txt"
    assert found[0].number == 1


def test_ingestion_skips_unchanged_document(tmp_path):
    doc = tmp_path / "facts.txt"
    doc.write_text("A small synthetic fact.", encoding="utf-8")
    client = Mock()
    client.models.embed_content.return_value.embeddings = [pytypes.SimpleNamespace(values=[1.0, 0.0])]
    store = VectorStore(tmp_path / "index.sqlite3")
    assert ingest_paths(client, store, [doc]) == (1, 0, [])
    assert ingest_paths(client, store, [doc]) == (0, 1, [])
    assert client.models.embed_content.call_count == 1


def test_context_construction_keeps_source_metadata():
    context, sources = build_context("When?", [RetrievedChunk("sample.txt", 3, "On Tuesday", 0.9)])
    payload = json.loads(context)
    assert payload["passages"]["1"] == {"source": "sample.txt", "chunk": 3, "text": "On Tuesday"}
    assert sources[1].source == "sample.txt"


class FakeRetriever:
    def __init__(self, results):
        self.results = results

    def search(self, _question):
        return self.results


def test_answer_generation_and_source_attribution():
    client = Mock()
    client.models.generate_content.return_value.text = json.dumps({"answer": "The class is Tuesday.", "source_ids": [1]})
    chunks = [RetrievedChunk("handbook.txt", 2, "Class meets Tuesday.", 0.8)]
    result = DocumentAssistant(client, "gemini-test", FakeRetriever(chunks)).ask("When is class?")
    assert result == "The class is Tuesday.\nSources:\n[1] handbook.txt (chunk 2)"
    request = json.loads(client.models.generate_content.call_args.kwargs["contents"])
    assert request["passages"]["1"]["text"] == "Class meets Tuesday."
    config = client.models.generate_content.call_args.kwargs["config"]
    assert isinstance(config, types.GenerateContentConfig)
    assert config.response_json_schema == GroundedAnswer.model_json_schema()
    assert config.response_schema is None


def test_installed_sdk_serializes_response_json_schema_without_network():
    answer_body = json.dumps({"answer": "The class is Tuesday.", "source_ids": [1]})
    payload = {"candidates": [{"content": {"role": "model", "parts": [{"text": answer_body}]}}]}
    reply = Mock(headers={}, response_stream=[json.dumps(payload)])
    retriever = FakeRetriever([RetrievedChunk("handbook.txt", 2, "Class meets Tuesday.", 0.8)])
    with genai.Client(api_key="dummy") as client:
        assistant = DocumentAssistant(client, "gemini-3.5-flash-lite", retriever)
        with pytest.MonkeyPatch.context() as monkeypatch:
            sender = Mock(return_value=reply)
            monkeypatch.setattr(client._api_client, "_request", sender)
            result = assistant.ask("When is class?")
        assert result.startswith("The class is Tuesday.")
        wire_body = str(sender.call_args.args[0].data)
        assert "responseJsonSchema" in wire_body
        assert "responseSchema" not in wire_body
        assert "additionalProperties" in wire_body


def test_empty_retrieval_returns_not_found_without_generation():
    client = Mock()
    result = DocumentAssistant(client, "gemini-test", FakeRetriever([])).ask("What is the price?")
    assert result == NOT_FOUND
    client.models.generate_content.assert_not_called()


def test_invalid_source_ids_are_not_shown_as_citations():
    client = Mock()
    client.models.generate_content.return_value.text = json.dumps({"answer": "Unsupported", "source_ids": [9]})
    result = DocumentAssistant(client, "gemini-test", FakeRetriever([RetrievedChunk("a.txt", 1, "Text", 0.8)])).ask("Question")
    assert result == NOT_FOUND


def test_api_failure_and_malformed_response_are_safe():
    client = Mock()
    client.models.generate_content.side_effect = RuntimeError("secret-token-never-display")
    with pytest.raises(RagError) as error:
        DocumentAssistant(client, "gemini-test", FakeRetriever([RetrievedChunk("a.txt", 1, "Text", 0.8)])).ask("Question")
    assert "secret-token" not in str(error.value)
    client.models.generate_content.side_effect = None
    client.models.generate_content.return_value.text = "not JSON"
    with pytest.raises(RagError, match="malformed"):
        DocumentAssistant(client, "gemini-test", FakeRetriever([RetrievedChunk("a.txt", 1, "Text", 0.8)])).ask("Question")


@pytest.mark.parametrize(
    ("code", "status", "expected"),
    [
        (400, "INVALID_ARGUMENT", "Check its JSON schema"),
        (403, "PERMISSION_DENIED", "Check API permissions"),
        (404, "NOT_FOUND", "requested model"),
        (429, "RESOURCE_EXHAUSTED", "quota was reached"),
        (500, "INTERNAL", "internal server error"),
    ],
)
def test_http_errors_include_safe_status_message_and_provider_reason(code, status, expected):
    failure = errors.APIError(
        code,
        {
            "error": {
                "status": status,
                "message": "Request failed with api_key=sample-dummy-secret",
                "details": [{"reason": "SAFE_REASON", "domain": "generativelanguage.googleapis.com", "secret": "do-not-print"}],
            }
        },
    )
    message = describe_failure("Answer generation", failure)
    assert f"HTTP {code}" in message
    assert status in message
    assert expected in message
    assert "SAFE_REASON" in message
    assert "[redacted]" in message
    assert "AIza" not in message
    assert "sample-dummy-secret" not in message
    assert "do-not-print" not in message


@pytest.mark.parametrize("failure", [TimeoutError("secret"), ConnectionError("secret")])
def test_network_errors_are_distinguished_without_raw_details(failure):
    message = describe_failure("Answer generation", failure)
    assert "network or timeout error" in message
    assert "secret" not in message


def test_missing_api_key_is_handled_without_client_creation(monkeypatch, capsys):
    monkeypatch.setattr(main, "load_dotenv", lambda *_args: None)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(main.genai, "Client", Mock(side_effect=AssertionError("client must not be created")))
    assert main.main(["ask", "hello"]) == 1
    assert "GEMINI_API_KEY is missing" in capsys.readouterr().out
