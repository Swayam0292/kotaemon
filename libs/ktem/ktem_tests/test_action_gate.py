import sqlite3

import pytest

from ktem.reasoning.action_gate import (
    ACTION_REGISTRY,
    APPROVED,
    EXECUTED,
    HELD,
    HUMAN_OVERRIDDEN,
    ActionGateError,
    approve_override,
    create_request,
    execute,
    get_audit_log,
    get_request,
    reject,
)


def _verification(verdict="SUPPORTED", check_ok=True):
    return {
        "claims": [{"id": 1, "claim": "The payment is due today."}],
        "results": [
            {
                "id": 1,
                "verdict": verdict,
                "evidence_ids": ["E1"],
                "quote": "Payment is due today.",
                "reason": "The evidence says the payment is due today.",
            }
        ],
        "reasons": [],
        "check_ok": check_ok,
    }


def _contradiction_check(conflicts=None, check_ok=True):
    return {"conflicts": conflicts or [], "check_ok": check_ok}


def _create_request(tmp_path, *, verdict="SUPPORTED", check_ok=True, conflicts=None):
    return create_request(
        question="Release the payment.",
        answer="The payment is due today.",
        action_name="release_payment",
        action_params={"amount": 25},
        verification=_verification(verdict, check_ok),
        contradiction_check=_contradiction_check(conflicts),
        db_path=tmp_path / "actions.sqlite3",
    )


def test_unsupported_claim_is_held_and_cannot_execute(tmp_path):
    request = _create_request(tmp_path, verdict="UNSUPPORTED")

    assert request.status == HELD
    with pytest.raises(ActionGateError, match="cannot be executed"):
        execute(request.id, tmp_path / "actions.sqlite3")


def test_conflict_is_held(tmp_path):
    conflict = {
        "topic": "due date",
        "quote_a": "due today",
        "quote_b": "due tomorrow",
    }
    request = _create_request(tmp_path, conflicts=[conflict])

    assert request.status == HELD
    assert request.conflicts == [conflict]


def test_failed_check_is_held(tmp_path):
    request = _create_request(tmp_path, check_ok=False)

    assert request.status == HELD


def test_supported_claims_approve_and_execute_only_once(tmp_path, monkeypatch):
    db_path = tmp_path / "actions.sqlite3"
    calls = []
    monkeypatch.setitem(
        ACTION_REGISTRY,
        "release_payment",
        lambda params: calls.append(params) or "payment stub",
    )

    request = _create_request(tmp_path)
    assert request.status == APPROVED
    assert request.claim_results[0]["quote"] == "Payment is due today."
    assert execute(request.id, db_path) == "payment stub"
    assert get_request(request.id, db_path).status == EXECUTED
    with pytest.raises(ActionGateError, match="cannot be executed"):
        execute(request.id, db_path)
    assert calls == [{"amount": 25}]


def test_override_requires_reason_and_executes(tmp_path):
    db_path = tmp_path / "actions.sqlite3"
    request = _create_request(tmp_path, verdict="UNSUPPORTED")

    with pytest.raises(ActionGateError, match="written reason"):
        approve_override(request.id, "reviewer", "  ", db_path)

    overridden = approve_override(
        request.id, "reviewer", "Reviewed the original invoice.", db_path
    )
    assert overridden.status == HUMAN_OVERRIDDEN
    assert overridden.decision_note == "Reviewed the original invoice."
    assert execute(request.id, db_path)
    assert get_request(request.id, db_path).status == EXECUTED


def test_rejected_request_cannot_execute(tmp_path):
    db_path = tmp_path / "actions.sqlite3"
    request = _create_request(tmp_path)
    assert (
        reject(request.id, "reviewer", "Do not release.", db_path).status == "REJECTED"
    )

    with pytest.raises(ActionGateError, match="cannot be executed"):
        execute(request.id, db_path)


def test_unknown_action_is_refused(tmp_path):
    with pytest.raises(ActionGateError, match="Unknown action"):
        create_request(
            question="Do something.",
            answer="Done.",
            action_name="delete_account",
            action_params={},
            verification=_verification(),
            contradiction_check=_contradiction_check(),
            db_path=tmp_path / "actions.sqlite3",
        )


def test_audit_log_is_append_only_and_has_one_entry_per_event(tmp_path):
    db_path = tmp_path / "actions.sqlite3"
    request = _create_request(tmp_path, verdict="UNSUPPORTED")
    reject(request.id, "reviewer", "Not approved.", db_path)
    events = get_audit_log(request.id, db_path)
    assert [entry["event"] for entry in events] == ["created", "rejected"]

    with sqlite3.connect(db_path) as connection:
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            connection.execute("UPDATE audit_log SET note = 'changed'")
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            connection.execute("DELETE FROM audit_log")

    assert get_audit_log(request.id, db_path) == events
