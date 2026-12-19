import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

from kotaemon.base import RetrievedDocument

embedding_manager = ModuleType("ktem.embeddings.manager")
embedding_manager.embedding_models_manager = SimpleNamespace(get_default=lambda: None)
with patch.dict(sys.modules, {"ktem.embeddings.manager": embedding_manager}):
    from ktem.reasoning.truthengine import decide, detect_contradictions


class FakeLLM:
    def __init__(self, response: str):
        self.response = response
        self.temperatures = []

    def invoke(self, messages, **kwargs):
        self.temperatures.append(kwargs.get("temperature"))
        return SimpleNamespace(text=self.response)


def make_doc(text: str, filename: str) -> RetrievedDocument:
    return RetrievedDocument(
        text=text,
        metadata={"file_name": filename, "page_label": "1"},
    )


def test_detects_conflicting_refund_periods_and_holds():
    docs = [
        make_doc("Customers can request a refund within 14 days.", "policy-a.pdf"),
        make_doc("Customers can request a refund within 30 days.", "policy-b.pdf"),
    ]
    llm = FakeLLM(
        '{"conflicts":[{"topic":"refund period","evidence_id_a":"E1",'
        '"quote_a":"refund within 14 days","evidence_id_b":"E2",'
        '"quote_b":"refund within 30 days",'
        '"explanation":"The stated refund periods differ."}]}'
    )

    contradiction_check = detect_contradictions(llm, docs)
    decision = decide(
        {
            "claims": [{"id": 1, "claim": "Refunds are available."}],
            "results": [{"id": 1, "verdict": "SUPPORTED", "reason": "Supported."}],
            "reasons": [],
            "check_ok": True,
        },
        contradiction_check,
    )

    assert len(contradiction_check["conflicts"]) == 1
    assert contradiction_check["check_ok"] is True
    assert llm.temperatures == [0]
    assert decision["status"] == "HOLD"
    assert decision["conflicts"] == contradiction_check["conflicts"]


def test_complementary_evidence_has_no_conflicts():
    docs = [
        make_doc("Customers may request a refund within 14 days.", "policy.pdf"),
        make_doc("Refunds are processed within 5 business days.", "faq.pdf"),
    ]
    llm = FakeLLM('{"conflicts":[]}')

    contradiction_check = detect_contradictions(llm, docs)

    assert contradiction_check == {"conflicts": [], "check_ok": True}
    assert llm.temperatures == [0]
