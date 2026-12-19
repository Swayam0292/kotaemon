import html
import json
import logging
import re
import threading
from typing import Generator

from kotaemon.base import Document, HumanMessage, RetrievedDocument
from kotaemon.indices.qa.utils import replace_think_tag_with_details
from kotaemon.llms import ChatLLM

from .simple import FullQAPipeline

logger = logging.getLogger(__name__)


EXTRACT_PROMPT = """You are a precise claim extractor.

Break the ANSWER below into atomic factual claims. Rules:
- Each claim must be one self-contained statement that can be checked on its own. Replace pronouns like "it" or "they" with the actual subject.
- Keep numbers, dates, names and units exactly as written.
- Include any claim that states or implies an action, decision or recommendation.
- Skip greetings, hedges, and opinions that make no checkable assertion.
- Do not add anything that is not in the ANSWER.

Return ONLY valid JSON, with no markdown and no commentary:
{"claims": [{"id": 1, "claim": "..."}]}

ANSWER:
<<ANSWER>>
"""

VERIFY_PROMPT = """You are a strict fact-verification judge.
Check each CLAIM using ONLY the EVIDENCE chunks below. Do not use outside knowledge.

Verdicts:
- SUPPORTED: the evidence clearly states the claim or directly entails it.
- CONTRADICTED: the evidence states something that conflicts with the claim (a different number, date or name, or the opposite).
- UNSUPPORTED: the evidence does not address the claim, or supports it only partly or loosely.
If you are unsure, choose UNSUPPORTED. Never guess SUPPORTED.

For each claim return:
- id: the claim id
- verdict: one of the three above
- evidence_ids: the ids of the chunks used, or [] if none
- quote: the shortest exact text copied from the evidence that justifies the verdict, or "" if none
- reason: one short sentence

Return ONLY valid JSON, with no markdown and no commentary:
{"results": [{"id": 1, "verdict": "SUPPORTED", "evidence_ids": ["E1"], "quote": "...", "reason": "..."}]}

CLAIMS:
<<CLAIMS>>

EVIDENCE:
<<EVIDENCE>>
"""

CONTRADICTION_PROMPT = """You are a contradiction detector.
Compare the EVIDENCE chunks below and find statements that directly conflict with each other about the SAME subject (a different number, date, name, or condition, or opposite claims).

Rules:
- Use ONLY the evidence. No outside knowledge.
- Do NOT flag chunks that are merely different, complementary, or about different subjects, versions, or time periods.
- Prefer conflicts between different sources, but conflicts inside one source count too.
- Copy each quote EXACTLY from its chunk. Do not paraphrase.
- If there are no real conflicts, return an empty list.

Return ONLY valid JSON, with no markdown and no commentary:
{"conflicts": [{"topic": "...", "evidence_id_a": "E1", "quote_a": "...", "evidence_id_b": "E2", "quote_b": "...", "explanation": "one short sentence"}]}

EVIDENCE:
<<EVIDENCE>>
"""

_VALID_VERDICTS = {"SUPPORTED", "CONTRADICTED", "UNSUPPORTED"}


def _source_label(doc: RetrievedDocument) -> str:
    metadata = doc.metadata or {}
    source = metadata.get("file_name") or metadata.get("filename") or "-"
    page = metadata.get("page_label") or metadata.get("page")
    if page:
        return f"{source}, page {page}"
    return str(source)


def build_evidence_block(docs: list[RetrievedDocument]) -> str:
    chunks = []
    for index, doc in enumerate(docs, start=1):
        chunks.append(
            f"[E{index}] source: {_source_label(doc)}\n{doc.text or ''}"
        )
    return "\n\n".join(chunks)


def _parse_json_response(response) -> dict:
    text = response.text if hasattr(response, "text") else str(response)
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, count=1, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text, count=1)
    parsed = json.loads(text)
    if not isinstance(parsed, dict):
        raise ValueError("The LLM response must be a JSON object.")
    return parsed


def _normalized_text(text: str) -> str:
    return " ".join(text.split()).casefold()


def _call_json_llm(llm: ChatLLM, prompt: str) -> dict:
    response = llm.invoke([HumanMessage(content=prompt)], temperature=0)
    return _parse_json_response(response)


def detect_contradictions(
    llm: ChatLLM, docs: list[RetrievedDocument], max_docs: int = 8
) -> dict:
    try:
        selected_docs = docs[:max_docs]
        evidence = build_evidence_block(selected_docs)
        prompt = CONTRADICTION_PROMPT.replace("<<EVIDENCE>>", evidence)
        parsed = _call_json_llm(llm, prompt)
        proposed_conflicts = parsed.get("conflicts")
        if not isinstance(proposed_conflicts, list):
            raise ValueError("The LLM response must include a conflicts list.")

        chunks = {f"E{index}": doc.text or "" for index, doc in enumerate(selected_docs, 1)}
        conflicts = []
        for conflict in proposed_conflicts:
            if not isinstance(conflict, dict):
                continue
            evidence_id_a = conflict.get("evidence_id_a")
            evidence_id_b = conflict.get("evidence_id_b")
            quote_a = conflict.get("quote_a")
            quote_b = conflict.get("quote_b")
            if (
                evidence_id_a not in chunks
                or evidence_id_b not in chunks
                or not isinstance(quote_a, str)
                or not isinstance(quote_b, str)
                or not quote_a.strip()
                or not quote_b.strip()
                or _normalized_text(quote_a)
                not in _normalized_text(chunks[evidence_id_a])
                or _normalized_text(quote_b)
                not in _normalized_text(chunks[evidence_id_b])
            ):
                continue

            conflicts.append(
                {
                    "topic": str(conflict.get("topic", "")),
                    "evidence_id_a": evidence_id_a,
                    "quote_a": quote_a,
                    "evidence_id_b": evidence_id_b,
                    "quote_b": quote_b,
                    "explanation": str(conflict.get("explanation", "")),
                }
            )
        return {"conflicts": conflicts, "check_ok": True}
    except Exception:
        logger.exception("Failed to check retrieved evidence for contradictions")
        return {"conflicts": [], "check_ok": False}


def decide(verification: dict, contradiction_check: dict) -> dict:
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
        "HOLD"
        if has_unsupported_claim or conflicts or not check_ok
        else "APPROVED"
    )
    return {"status": status, "reasons": reasons, "conflicts": conflicts}


def render_truthengine_report(decision: dict, docs: list[RetrievedDocument]) -> str:
    conflicts = decision["conflicts"]
    conflict_count = len(conflicts)
    conflict_label = "conflict" if conflict_count == 1 else "conflicts"
    sections = [
        "<section class='truthengine-report'>",
        (
            f"<h3>TruthEngine: {html.escape(decision['status'])} "
            f"({conflict_count} {conflict_label})</h3>"
        ),
        "<h4>Reasons</h4>",
    ]

    reasons = decision["reasons"]
    if reasons:
        sections.append("<ul>")
        sections.extend(f"<li>{html.escape(reason)}</li>" for reason in reasons)
        sections.append("</ul>")
    else:
        sections.append("<p>No unsupported claims were identified.</p>")

    sections.append(f"<h4>Conflicting sources ({conflict_count})</h4>")
    if not conflicts:
        sections.append("<p>No conflicting sources detected.</p>")
    else:
        sections.append("<ul>")
        for conflict in conflicts:
            id_a = conflict["evidence_id_a"]
            id_b = conflict["evidence_id_b"]
            index_a = int(id_a[1:]) - 1
            index_b = int(id_b[1:]) - 1
            source_a = _source_label(docs[index_a])
            source_b = _source_label(docs[index_b])
            sections.append(
                "<li>"
                f"<strong>{html.escape(conflict['topic'])}</strong>: "
                f"[{html.escape(source_a)} + "
                f"&quot;{html.escape(conflict['quote_a'])}&quot;] vs "
                f"[{html.escape(source_b)} + "
                f"&quot;{html.escape(conflict['quote_b'])}&quot;]. "
                f"{html.escape(conflict['explanation'])}"
                "</li>"
            )
        sections.append("</ul>")
    sections.append("</section>")
    return "".join(sections)


class TruthEnginePipeline(FullQAPipeline):
    """Full QA pipeline with claim verification and evidence contradiction checks."""

    build_evidence_block = staticmethod(build_evidence_block)
    detect_contradictions = staticmethod(detect_contradictions)
    decide = staticmethod(decide)

    def verify_answer(
        self, llm: ChatLLM, answer: str, docs: list[RetrievedDocument]
    ) -> dict:
        try:
            extracted = _call_json_llm(
                llm, EXTRACT_PROMPT.replace("<<ANSWER>>", answer)
            )
            claims = extracted.get("claims")
            if not isinstance(claims, list):
                raise ValueError("The LLM response must include a claims list.")
            if any(
                not isinstance(claim, dict)
                or not isinstance(claim.get("id"), int)
                or not isinstance(claim.get("claim"), str)
                for claim in claims
            ):
                raise ValueError("The LLM returned an invalid claim.")

            claims_block = "\n".join(
                f"{claim['id']}. {claim['claim']}" for claim in claims
            )
            prompt = (
                VERIFY_PROMPT.replace("<<CLAIMS>>", claims_block)
                .replace("<<EVIDENCE>>", build_evidence_block(docs))
            )
            verified = _call_json_llm(llm, prompt)
            results = verified.get("results")
            if not isinstance(results, list):
                raise ValueError("The LLM response must include a results list.")

            claim_ids = {claim["id"] for claim in claims}
            result_ids = set()
            for result in results:
                if (
                    not isinstance(result, dict)
                    or result.get("id") not in claim_ids
                    or result.get("id") in result_ids
                    or result.get("verdict") not in _VALID_VERDICTS
                ):
                    raise ValueError("The LLM returned an invalid claim verdict.")
                result_ids.add(result["id"])
            if result_ids != claim_ids:
                raise ValueError("The LLM did not return a verdict for every claim.")

            reasons = [
                f"Claim {result['id']}: {result['verdict']}. {result.get('reason', '')}"
                for result in results
                if result["verdict"] != "SUPPORTED"
            ]
            return {
                "claims": claims,
                "results": results,
                "reasons": reasons,
                "check_ok": True,
            }
        except Exception:
            logger.exception("Failed to verify answer claims")
            return {
                "claims": [],
                "results": [],
                "reasons": [],
                "check_ok": False,
            }

    def stream(  # type: ignore
        self, message: str, conv_id: str, history: list, **kwargs  # type: ignore
    ) -> Generator[Document, None, Document]:
        if self.use_rewrite and self.rewrite_pipeline:
            message = self.rewrite_pipeline(question=message).text

        docs, infos = self.retrieve(message, history)
        yield from infos
        evidence_mode, evidence, images = self.evidence_pipeline(docs).content

        def generate_relevant_scores():
            nonlocal docs
            docs = self.retrievers[0].generate_relevant_scores(message, docs)

        if evidence and self.retrievers:
            scoring_thread = threading.Thread(target=generate_relevant_scores)
            scoring_thread.start()
        else:
            scoring_thread = None

        answer = yield from self.answering_pipeline.stream(
            question=message,
            history=history,
            evidence=evidence,
            evidence_mode=evidence_mode,
            images=images,
            conv_id=conv_id,
            **kwargs,
        )

        review_docs = docs[:]
        llm = self.answering_pipeline.llm
        verification = self.verify_answer(llm, answer.text, review_docs)
        contradiction_check = detect_contradictions(llm, review_docs)
        decision = decide(verification, contradiction_check)
        answer.metadata["truthengine"] = {
            **decision,
            "claims": verification["claims"],
            "results": verification["results"],
            "check_ok": verification["check_ok"]
            and contradiction_check["check_ok"],
        }

        if scoring_thread:
            scoring_thread.join()

        processed_answer = replace_think_tag_with_details(answer.text)
        if processed_answer != answer.text:
            yield Document(channel="chat", content=None)
            yield Document(channel="chat", content=processed_answer)

        citation_outputs = list(self.show_citations_and_addons(answer, docs, message))
        yield Document(channel="info", content=None)
        yield Document(
            channel="info",
            content=render_truthengine_report(decision, review_docs[:8]),
        )
        for output in citation_outputs:
            if output.content is not None:
                yield output

        return answer

    @classmethod
    def get_info(cls) -> dict:
        return {
            "id": "truthengine",
            "name": "TruthEngine",
            "description": (
                "Answers questions with retrieved evidence, verifies factual claims, "
                "and holds responses when claims are unsupported or evidence conflicts."
            ),
        }
