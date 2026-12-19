import json
import logging
import os
import sqlite3
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Generator, cast
from uuid import uuid4

logger = logging.getLogger(__name__)

HELD = "HELD"
APPROVED = "APPROVED"
HUMAN_OVERRIDDEN = "HUMAN_OVERRIDDEN"
REJECTED = "REJECTED"
EXECUTED = "EXECUTED"


class ActionGateError(RuntimeError):
    """Raised when an action request cannot transition to the requested state."""


def _empty_dict() -> dict[str, Any]:
    return {}


def _empty_string_list() -> list[str]:
    return []


def _empty_dict_list() -> list[dict[str, Any]]:
    return []


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class ActionRequest:
    id: str = field(default_factory=lambda: str(uuid4()))
    created_at: str = field(default_factory=_timestamp)
    question: str = ""
    answer: str = ""
    action_name: str = ""
    action_params: dict[str, Any] = field(default_factory=_empty_dict)
    status: str = HELD
    reasons: list[str] = field(default_factory=_empty_string_list)
    claim_results: list[dict[str, Any]] = field(default_factory=_empty_dict_list)
    conflicts: list[dict[str, Any]] = field(default_factory=_empty_dict_list)
    decided_by: str = "truthengine"
    decision_note: str = ""
    decided_at: str = field(default_factory=_timestamp)


ActionHandler = Callable[[dict[str, Any]], str]


def _log_stub_action(action_name: str) -> ActionHandler:
    def handler(action_params: dict[str, Any]) -> str:
        logger.info("Stub action %s would run with params: %s", action_name, action_params)
        return f"{action_name} logged (stub only; no external action was performed)."

    return handler


ACTION_REGISTRY: dict[str, ActionHandler] = {
    "send_email": _log_stub_action("send_email"),
    "release_payment": _log_stub_action("release_payment"),
}


def _database_path(db_path: str | Path | None = None) -> Path:
    if db_path is not None:
        return Path(db_path)

    configured_dir = os.environ.get("KH_APP_DATA_DIR")
    app_data_dir = (
        Path(configured_dir)
        if configured_dir
        else Path(__file__).resolve().parents[4] / "ktem_app_data"
    )
    return app_data_dir / "truthengine_actions.sqlite3"


@contextmanager
def _connection(
    db_path: str | Path | None = None, *, immediate: bool = False
) -> Generator[sqlite3.Connection, None, None]:
    path = _database_path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=30, isolation_level=None)
    connection.row_factory = sqlite3.Row
    try:
        connection.execute("PRAGMA foreign_keys = ON")
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS action_requests (
                id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                question TEXT NOT NULL,
                answer TEXT NOT NULL,
                action_name TEXT NOT NULL,
                action_params TEXT NOT NULL,
                status TEXT NOT NULL,
                reasons TEXT NOT NULL,
                claim_results TEXT NOT NULL,
                conflicts TEXT NOT NULL,
                decided_by TEXT NOT NULL,
                decision_note TEXT NOT NULL,
                decided_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS audit_log (
                id TEXT PRIMARY KEY,
                request_id TEXT NOT NULL REFERENCES action_requests(id),
                event TEXT NOT NULL,
                actor TEXT NOT NULL,
                note TEXT NOT NULL,
                timestamp TEXT NOT NULL
            );
            CREATE TRIGGER IF NOT EXISTS audit_log_no_update
            BEFORE UPDATE ON audit_log
            BEGIN
                SELECT RAISE(ABORT, 'audit_log rows are append-only');
            END;
            CREATE TRIGGER IF NOT EXISTS audit_log_no_delete
            BEFORE DELETE ON audit_log
            BEGIN
                SELECT RAISE(ABORT, 'audit_log rows are append-only');
            END;
            """
        )
        connection.execute("BEGIN IMMEDIATE" if immediate else "BEGIN")
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, default=str)


def _request_from_row(row: sqlite3.Row) -> ActionRequest:
    return ActionRequest(
        id=row["id"],
        created_at=row["created_at"],
        question=row["question"],
        answer=row["answer"],
        action_name=row["action_name"],
        action_params=json.loads(row["action_params"]),
        status=row["status"],
        reasons=json.loads(row["reasons"]),
        claim_results=json.loads(row["claim_results"]),
        conflicts=json.loads(row["conflicts"]),
        decided_by=row["decided_by"],
        decision_note=row["decision_note"],
        decided_at=row["decided_at"],
    )


def _record_event(
    connection: sqlite3.Connection,
    request_id: str,
    event: str,
    actor: str,
    note: str,
) -> None:
    connection.execute(
        """
        INSERT INTO audit_log (id, request_id, event, actor, note, timestamp)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (str(uuid4()), request_id, event, actor, note, _timestamp()),
    )


def _save_request(connection: sqlite3.Connection, request: ActionRequest) -> None:
    values = asdict(request)
    connection.execute(
        """
        INSERT INTO action_requests (
            id, created_at, question, answer, action_name, action_params, status,
            reasons, claim_results, conflicts, decided_by, decision_note, decided_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            values["id"],
            values["created_at"],
            values["question"],
            values["answer"],
            values["action_name"],
            _json(values["action_params"]),
            values["status"],
            _json(values["reasons"]),
            _json(values["claim_results"]),
            _json(values["conflicts"]),
            values["decided_by"],
            values["decision_note"],
            values["decided_at"],
        ),
    )


def _dict_list(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        return []
    items = cast(list[Any], value)
    records: list[dict[str, Any]] = []
    for item in items:
        if isinstance(item, dict):
            records.append(cast(dict[str, Any], item))
    return records


def _claim_snapshot(verification: Any) -> list[dict[str, Any]]:
    if not isinstance(verification, dict):
        return []
    verification_data = cast(dict[str, Any], verification)
    claims = _dict_list(verification_data.get("claims", []))
    results = _dict_list(verification_data.get("results", []))

    results_by_id: dict[Any, dict[str, Any]] = {}
    for result in results:
        results_by_id[result.get("id")] = dict(result)
    snapshots: list[dict[str, Any]] = []
    seen_ids: set[Any] = set()
    for claim in claims:
        claim_id = claim.get("id")
        result = results_by_id.get(claim_id, {})
        snapshots.append({**dict(claim), **result})
        seen_ids.add(claim_id)
    snapshots.extend(
        dict(result)
        for result in results
        if result.get("id") not in seen_ids
    )
    return snapshots


def decide(
    verification: dict[str, Any], contradiction_check: dict[str, Any]
) -> dict[str, Any]:
    results = verification.get("results", [])
    conflicts = contradiction_check.get("conflicts", [])
    check_ok = verification.get("check_ok", False) and contradiction_check.get(
        "check_ok", False
    )
    reasons = list(verification.get("reasons", []))

    for result in results:
        if result.get("verdict") != "SUPPORTED":
            reason = (
                f"Claim {result.get('id')}: {result.get('verdict', 'UNSUPPORTED')}. "
                f"{result.get('reason', '')}"
            ).strip()
            if reason not in reasons:
                reasons.append(reason)

    if not verification.get("check_ok", False):
        reasons.append("Claim verification could not be completed.")
    if not contradiction_check.get("check_ok", False):
        reasons.append("Evidence contradiction checking could not be completed.")
    if conflicts:
        reasons.append(f"{len(conflicts)} conflict(s) were found in the evidence.")

    has_unsupported_claim = any(
        result.get("verdict") != "SUPPORTED" for result in results
    )
    status = (
        "HOLD" if has_unsupported_claim or conflicts or not check_ok else APPROVED
    )
    return {"status": status, "reasons": reasons, "conflicts": conflicts}


def create_request(
    question: str,
    answer: str,
    action_name: str,
    action_params: Any,
    verification: Any,
    contradiction_check: Any,
    db_path: str | Path | None = None,
) -> ActionRequest:
    if action_name not in ACTION_REGISTRY:
        raise ActionGateError(f"Unknown action name: {action_name}")
    if not isinstance(action_params, dict):
        raise ActionGateError("Action parameters must be a dictionary.")

    claims = _claim_snapshot(verification)
    contradiction_data = (
        cast(dict[str, Any], contradiction_check)
        if isinstance(contradiction_check, dict)
        else {}
    )
    conflicts = _dict_list(
        contradiction_data.get("conflicts", [])
    )

    status = HELD
    reasons: list[str] = []
    decision_note = "Evidence checks did not pass; action held."
    try:
        verification_data = cast(dict[str, Any], verification)
        decision = decide(verification_data, contradiction_data)
        decision_reasons = decision.get("reasons", [])
        reasons = (
            [str(reason) for reason in cast(list[Any], decision_reasons)]
            if isinstance(decision_reasons, list)
            else []
        )
        verification_ok = (
            verification_data.get("check_ok") is True
        )
        contradictions_ok = contradiction_data.get("check_ok") is True
        claims = _dict_list(verification_data.get("claims", []))
        results = _dict_list(verification_data.get("results", []))
        claim_ids = [claim.get("id") for claim in claims]
        result_ids = [result.get("id") for result in results]
        all_claims_supported = (
            bool(claims)
            and len(claim_ids) == len(set(claim_ids))
            and len(results) == len(claims)
            and set(result_ids) == set(claim_ids)
            and all(
                result.get("verdict") == "SUPPORTED"
                for result in results
            )
        )
        if (
            decision.get("status") == APPROVED
            and verification_ok
            and contradictions_ok
            and not conflicts
            and all_claims_supported
        ):
            status = APPROVED
            decision_note = "Evidence checks passed."
        elif not reasons:
            reasons.append("Evidence checks did not pass.")
    except Exception as exc:
        logger.exception("Action approval decision failed; holding action")
        reasons = [f"Decision failed closed: {type(exc).__name__}: {exc}"]

    request = ActionRequest(
        question=question,
        answer=answer,
        action_name=action_name,
        action_params=dict(cast(dict[str, Any], action_params)),
        status=status,
        reasons=reasons,
        claim_results=claims,
        conflicts=conflicts,
        decided_by="truthengine",
        decision_note=decision_note,
    )

    try:
        with _connection(db_path, immediate=True) as connection:
            _save_request(connection, request)
            _record_event(
                connection,
                request.id,
                "created",
                request.decided_by,
                request.decision_note,
            )
    except Exception as exc:
        logger.exception("Could not persist action request; action was not run")
        raise ActionGateError(
            "Could not persist the action request; the action was not run."
        ) from exc
    return request


def get_request(
    request_id: str, db_path: str | Path | None = None
) -> ActionRequest | None:
    with _connection(db_path) as connection:
        row = connection.execute(
            "SELECT * FROM action_requests WHERE id = ?", (request_id,)
        ).fetchone()
    return _request_from_row(row) if row else None


def list_requests(db_path: str | Path | None = None) -> list[ActionRequest]:
    with _connection(db_path) as connection:
        rows = connection.execute(
            "SELECT * FROM action_requests ORDER BY created_at DESC, id DESC"
        ).fetchall()
    return [_request_from_row(row) for row in rows]


def get_audit_log(
    request_id: str, db_path: str | Path | None = None
) -> list[dict[str, Any]]:
    with _connection(db_path) as connection:
        rows = connection.execute(
            """
            SELECT id, request_id, event, actor, note, timestamp
            FROM audit_log WHERE request_id = ? ORDER BY timestamp, id
            """,
            (request_id,),
        ).fetchall()
    return [cast(dict[str, Any], dict(row)) for row in rows]


def _reviewer(actor: Any) -> str:
    reviewer = actor.strip() if isinstance(actor, str) else ""
    if not reviewer:
        raise ActionGateError("Reviewer name is required.")
    return reviewer


def approve_override(
    request_id: str,
    actor: Any,
    note: Any,
    db_path: str | Path | None = None,
) -> ActionRequest:
    reviewer = _reviewer(actor)
    override_note = note.strip() if isinstance(note, str) else ""
    if not override_note:
        raise ActionGateError("A written reason is required to approve an override.")

    with _connection(db_path, immediate=True) as connection:
        row = connection.execute(
            "SELECT * FROM action_requests WHERE id = ?", (request_id,)
        ).fetchone()
        if row is None:
            raise ActionGateError(f"Action request not found: {request_id}")
        if row["status"] != HELD:
            raise ActionGateError("Only HELD action requests can be overridden.")
        decided_at = _timestamp()
        connection.execute(
            """
            UPDATE action_requests
            SET status = ?, decided_by = ?, decision_note = ?, decided_at = ?
            WHERE id = ?
            """,
            (HUMAN_OVERRIDDEN, reviewer, override_note, decided_at, request_id),
        )
        _record_event(connection, request_id, "human_override", reviewer, override_note)
        updated = connection.execute(
            "SELECT * FROM action_requests WHERE id = ?", (request_id,)
        ).fetchone()
    return _request_from_row(updated)


def reject(
    request_id: str,
    actor: Any,
    note: Any = "",
    db_path: str | Path | None = None,
) -> ActionRequest:
    reviewer = _reviewer(actor)
    rejection_note = note.strip() if isinstance(note, str) else ""
    with _connection(db_path, immediate=True) as connection:
        row = connection.execute(
            "SELECT * FROM action_requests WHERE id = ?", (request_id,)
        ).fetchone()
        if row is None:
            raise ActionGateError(f"Action request not found: {request_id}")
        if row["status"] not in (HELD, APPROVED):
            raise ActionGateError("Only HELD or APPROVED action requests can be rejected.")
        decided_at = _timestamp()
        connection.execute(
            """
            UPDATE action_requests
            SET status = ?, decided_by = ?, decision_note = ?, decided_at = ?
            WHERE id = ?
            """,
            (REJECTED, reviewer, rejection_note, decided_at, request_id),
        )
        _record_event(connection, request_id, "rejected", reviewer, rejection_note)
        updated = connection.execute(
            "SELECT * FROM action_requests WHERE id = ?", (request_id,)
        ).fetchone()
    return _request_from_row(updated)


def execute(request_id: str, db_path: str | Path | None = None) -> str:
    with _connection(db_path, immediate=True) as connection:
        row = connection.execute(
            "SELECT * FROM action_requests WHERE id = ?", (request_id,)
        ).fetchone()
        if row is None:
            raise ActionGateError(f"Action request not found: {request_id}")
        if row["status"] not in (APPROVED, HUMAN_OVERRIDDEN):
            raise ActionGateError(
                f"Action request {request_id} is {row['status']}; it cannot be executed."
            )

        handler = ACTION_REGISTRY.get(row["action_name"])
        if handler is None:
            raise ActionGateError(f"Unknown action name: {row['action_name']}")
        result = handler(json.loads(row["action_params"]))
        decided_at = _timestamp()
        connection.execute(
            "UPDATE action_requests SET status = ?, decided_at = ? WHERE id = ?",
            (EXECUTED, decided_at, request_id),
        )
        _record_event(connection, request_id, "executed", "system", str(result))
    return result
