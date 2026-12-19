import logging

import gradio as gr
from ktem.app import BasePage

from ktem.reasoning.action_gate import (
    ActionGateError,
    approve_override,
    execute,
    get_audit_log,
    get_request,
    list_requests,
    reject,
)

logger = logging.getLogger(__name__)


class ApprovalsPage(BasePage):
    def __init__(self, app):
        self._app = app
        self.on_building_ui()

    def on_building_ui(self):
        self.requests_table = gr.Dataframe(
            headers=["id", "time", "action", "status", "reason count"],
            datatype=["str", "str", "str", "str", "number"],
            value=self._request_rows(),
            type="array",
            interactive=False,
        )
        self.refresh_button = gr.Button("Refresh")
        self.selected_request_id = gr.State(value=None)

        with gr.Group():
            self.status = gr.Textbox(label="Status", interactive=False)
            self.question = gr.Textbox(label="Question", lines=2, interactive=False)
            self.answer = gr.Textbox(label="Answer", lines=6, interactive=False)
            self.claim_results = gr.JSON(label="Claim verdicts and quotes")
            self.conflicts = gr.JSON(label="Conflicts")
            self.action_params = gr.JSON(label="Action parameters")
            self.audit_log = gr.JSON(label="Audit log (read-only)")

            with gr.Row():
                self.reviewer_name = gr.Textbox(label="Reviewer name")
                self.decision_note = gr.Textbox(
                    label="Review note",
                    placeholder="A written reason is required to approve anyway.",
                )
            with gr.Row():
                self.approve_button = gr.Button(
                    "Approve anyway", interactive=False, variant="primary"
                )
                self.reject_button = gr.Button("Reject", interactive=False)
            self.action_result = gr.Textbox(label="Action result", interactive=False)

    def _request_rows(self):
        return [
            [
                request.id,
                request.created_at,
                request.action_name,
                request.status,
                len(request.reasons),
            ]
            for request in list_requests()
        ]

    def _detail_values(self, request_id, result=""):
        request = get_request(request_id) if request_id else None
        if request is None:
            return (
                "",
                "",
                "",
                [],
                [],
                {},
                [],
                gr.update(interactive=False),
                gr.update(interactive=False),
                result,
            )

        return (
            request.status,
            request.question,
            request.answer,
            request.claim_results,
            request.conflicts,
            request.action_params,
            get_audit_log(request.id),
            gr.update(interactive=request.status == "HELD"),
            gr.update(interactive=request.status in ("HELD", "APPROVED")),
            result,
        )

    def select_request(self, table_data, event: gr.SelectData):
        if not event.selected or table_data is None:
            return None, *self._detail_values(None)
        request_id = str(table_data[event.index[0]][0])
        return request_id, *self._detail_values(request_id)

    def approve_and_execute(self, request_id, actor, note):
        try:
            if not isinstance(note, str) or not note.strip():
                raise ActionGateError(
                    "A written reason is required to approve an override."
                )
            approve_override(request_id, actor, note)
            result = execute(request_id)
            result_text = f"Action executed: {result}"
        except Exception as exc:
            logger.exception("Could not approve and execute action request")
            result_text = f"Approval or execution failed: {exc}"
        return self._request_rows(), *self._detail_values(request_id, result_text)

    def reject_request(self, request_id, actor, note):
        try:
            reject(request_id, actor, note or "")
            result_text = "Action request rejected."
        except Exception as exc:
            logger.exception("Could not reject action request")
            result_text = f"Rejection failed: {exc}"
        return self._request_rows(), *self._detail_values(request_id, result_text)

    def on_register_events(self):
        self.refresh_button.click(
            self._request_rows,
            inputs=[],
            outputs=[self.requests_table],
        )
        detail_outputs = [
            self.status,
            self.question,
            self.answer,
            self.claim_results,
            self.conflicts,
            self.action_params,
            self.audit_log,
            self.approve_button,
            self.reject_button,
            self.action_result,
        ]
        self.requests_table.select(
            self.select_request,
            inputs=[self.requests_table],
            outputs=[self.selected_request_id] + detail_outputs,
            show_progress="hidden",
        )
        self.approve_button.click(
            self.approve_and_execute,
            inputs=[self.selected_request_id, self.reviewer_name, self.decision_note],
            outputs=[self.requests_table] + detail_outputs,
        )
        self.reject_button.click(
            self.reject_request,
            inputs=[self.selected_request_id, self.reviewer_name, self.decision_note],
            outputs=[self.requests_table] + detail_outputs,
        )
