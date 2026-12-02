"""FastAPI service.

    POST /audits                 start an audit (runs in the background)
    GET  /audits                 list audits
    GET  /audits/{id}            status, counts and cases
    GET  /audits/{id}/cases/{c}  one case with its full state
    GET  /reviews                findings waiting for an auditor
    GET  /reviews/{review_id}    one waiting finding
    POST /reviews/{review_id}    approve, edit or reject it
    GET  /audits/{id}/report     report as md, pdf or json (409 while reviews are open)
    GET  /audits/{id}/log        decision log with integrity check

Login and roles are out of scope for v1: the reviewer names themselves in each decision.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import BackgroundTasks, FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse, PlainTextResponse, Response
from pydantic import BaseModel, Field

from audit_copilot import __version__
from audit_copilot.agents.schemas import Finding, ReviewChoice, ReviewDecision
from audit_copilot.service import AuditService, ServiceError

log = logging.getLogger("audit_copilot.api")


class AuditRequest(BaseModel):
    limit: int | None = Field(default=None, ge=1, description="only the first N cases")
    rules_only: bool = Field(default=False, description="skip anomaly-only cases")


class ReviewRequest(BaseModel):
    decision: ReviewChoice
    reviewer: str = Field(min_length=1, max_length=100)
    comment: str = Field(default="", max_length=2_000)
    finding: Finding | None = None


def create_app(service: AuditService | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if getattr(app.state, "service", None) is None:
            app.state.service = AuditService.from_env()
        yield

    app = FastAPI(
        title="Agentic Audit Copilot",
        version=__version__,
        description="Flags suspicious transactions, justifies them against internal policies "
        "and writes audit-ready reports. All data is synthetic.",
        lifespan=lifespan,
    )
    app.state.service = service

    def svc(request: Request) -> AuditService:
        return request.app.state.service

    @app.exception_handler(ServiceError)
    async def service_error(_: Request, e: ServiceError) -> JSONResponse:
        body = {"detail": e.message}
        if e.details:
            body["problems"] = e.details
        return JSONResponse(status_code=e.status_code, content=body)

    @app.get("/health")
    def health(request: Request) -> dict:
        s = svc(request)
        return {"status": "ok", "version": __version__, "llm": s.llm.name,
                "policy_clauses": len(s.index.chunks)}

    def _run_in_background(s: AuditService, run_id: str) -> None:
        try:
            s.run_audit(run_id)
        except Exception:  # already recorded on the audit and in the decision log
            log.exception("audit %s failed", run_id)

    @app.post("/audits", status_code=202)
    def start_audit(body: AuditRequest, request: Request, tasks: BackgroundTasks) -> dict:
        s = svc(request)
        audit = s.create_audit(limit=body.limit, rules_only=body.rules_only)
        tasks.add_task(_run_in_background, s, audit["run_id"])
        return audit

    @app.get("/audits")
    def list_audits(request: Request) -> list[dict]:
        return svc(request).list_audits()

    @app.get("/audits/{run_id}")
    def get_audit(run_id: str, request: Request) -> dict:
        return svc(request).get_audit(run_id)

    @app.get("/audits/{run_id}/cases/{case_id}")
    def get_case(run_id: str, case_id: str, request: Request) -> dict:
        return svc(request).get_case(run_id, case_id)

    @app.get("/reviews")
    def list_reviews(request: Request, run_id: str | None = None) -> list[dict]:
        return svc(request).list_reviews(run_id)

    @app.get("/reviews/{review_id}")
    def get_review(review_id: str, request: Request) -> dict:
        return svc(request).get_review(review_id)

    @app.post("/reviews/{review_id}")
    def submit_review(review_id: str, body: ReviewRequest, request: Request) -> dict:
        try:
            decision = ReviewDecision(**body.model_dump())
        except ValueError as e:
            raise HTTPException(422, str(e)) from e
        return svc(request).submit_review(review_id, decision)

    @app.get("/audits/{run_id}/report")
    def report(
        run_id: str,
        request: Request,
        format: Literal["md", "pdf", "json"] = "md",
        draft: bool = Query(False, description="allow a draft while reviews are open"),
    ):
        out = svc(request).report(run_id, format, draft=draft)
        name = f"audit-report-{run_id}"
        if format == "pdf":
            return Response(out, media_type="application/pdf",
                            headers={"Content-Disposition": f'inline; filename="{name}.pdf"'})
        if format == "md":
            return PlainTextResponse(out, media_type="text/markdown; charset=utf-8")
        return out

    @app.get("/audits/{run_id}/log")
    def decision_log(run_id: str, request: Request, case_id: str | None = None,
                     limit: int | None = Query(None, ge=1, le=10_000)) -> dict:
        return svc(request).decision_log(run_id, case_id, limit)

    return app
