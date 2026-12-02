"""FastMCP Streamable HTTP server for contest deployment profile (TC-02, TC-03, ADR-016)."""

from __future__ import annotations

from typing import Any

from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecuritySettings
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings
from app.services.contest_mcp_tools import (
    get_contribution_report_service,
    get_decision_trace_service,
    get_evidence_service,
    get_project_structure_service,
    list_demo_projects_service,
    search_evidence_service,
    verify_claim_service,
)
from app.services.contest_repo_b import (
    get_registration_status_service,
    register_public_repo_service,
)


def create_contest_mcp_server(
    settings: Settings,
    session_factory: sessionmaker[Session],
) -> FastMCP:
    """Build FastMCP Streamable HTTP server exposing deterministic contest tools."""
    mcp = FastMCP(
        "devtrace-contest",
        stateless_http=True,
        json_response=True,
        streamable_http_path="/mcp",
        transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False),
    )

    @mcp.tool()
    def list_demo_projects(
        cursor: str | None = None,
        limit: int | None = None,
    ) -> dict[str, Any]:
        """조회 가능한 시연 및 공개 저장소 프로젝트 목록을 페이지 단위로 반환합니다.

        예시: list_demo_projects(limit=10)
        """
        with session_factory() as db:
            return list_demo_projects_service(db, settings, cursor=cursor, limit=limit)

    @mcp.tool()
    def get_contribution_report(
        project_id: str,
        cursor: str | None = None,
        limit: int | None = None,
    ) -> dict[str, Any]:
        """프로젝트의 사건·결정·주장 요약과 검증 상태별 개수를 페이지 단위로 반환합니다.

        예시: get_contribution_report(project_id="demo-proj-1", limit=10)
        """
        with session_factory() as db:
            return get_contribution_report_service(
                db, settings, project_id=project_id, cursor=cursor, limit=limit
            )

    @mcp.tool()
    def search_evidence(
        project_id: str,
        query: str = "",
        source_kind: str | None = None,
        cursor: str | None = None,
        limit: int | None = None,
    ) -> dict[str, Any]:
        """프로젝트 내부에서 질의어와 일치하는 근거 목록(locator 포함)을 검색합니다.

        예시: search_evidence(project_id="demo-proj-1", query="Bearer", limit=5)
        """
        with session_factory() as db:
            return search_evidence_service(
                db,
                settings,
                project_id=project_id,
                query=query,
                source_kind=source_kind,
                cursor=cursor,
                limit=limit,
            )

    @mcp.tool()
    def get_evidence(
        project_id: str,
        evidence_id: str,
    ) -> dict[str, Any]:
        """근거 1건의 안전한 발췌(safe_excerpt)와 출처 메타데이터를 반환합니다.

        예시: get_evidence(project_id="demo-proj-1", evidence_id="ev-1")
        """
        with session_factory() as db:
            return get_evidence_service(
                db, settings, project_id=project_id, evidence_id=evidence_id
            )

    @mcp.tool()
    def get_decision_trace(
        project_id: str,
        decision_id: str,
    ) -> dict[str, Any]:
        """결정 1건의 문제·대안·제약·결정 내용과 연결된 사건 이력을 반환합니다.

        예시: get_decision_trace(project_id="demo-proj-1", decision_id="dec-1")
        """
        with session_factory() as db:
            return get_decision_trace_service(
                db, settings, project_id=project_id, decision_id=decision_id
            )

    @mcp.tool()
    def verify_claim(
        project_id: str,
        statement: str,
        evidence_ids: list[str],
        claimed_status: str,
    ) -> dict[str, Any]:
        """주장에 인용된 근거 ID 존재·동일 프로젝트·기준 커밋·상태 정합성을 검증합니다.

        예시: verify_claim(project_id="demo-proj-1", statement="Bearer 도입",
        evidence_ids=["ev-1"], claimed_status="DIRECT_OBSERVED")
        """
        with session_factory() as db:
            return verify_claim_service(
                db,
                settings,
                project_id=project_id,
                statement=statement,
                evidence_ids=evidence_ids,
                claimed_status=claimed_status,
            )

    @mcp.tool()
    def get_project_structure(
        project_id: str,
    ) -> dict[str, Any]:
        """Git 트리(또는 근거 locator) 기반의 결정적 디렉터리·설정·진입점 요약을 반환합니다.

        예시: get_project_structure(project_id="demo-proj-1")
        """
        with session_factory() as db:
            return get_project_structure_service(db, settings, project_id=project_id)

    @mcp.tool()
    def register_public_repo(
        repository_url: str,
        project_name: str | None = None,
    ) -> dict[str, Any]:
        """공개 GitHub 저장소(경로 B) 비동기 등록 작업을 접수하고 작업 ID를 즉시 반환합니다.

        예시: register_public_repo(
        repository_url="https://github.com/example-org/sample-repo")
        """
        return register_public_repo_service(
            session_factory,
            settings,
            repository_url=repository_url,
            project_name=project_name,
            run_async=True,
        )

    @mcp.tool()
    def get_registration_status(
        job_id: str,
    ) -> dict[str, Any]:
        """경로 B 공개 GitHub 등록 작업의 DB 저장 상태와 Git 기반 분석 요약을 조회합니다.

        예시: get_registration_status(job_id="job-1234abcd5678")
        """
        with session_factory() as db:
            return get_registration_status_service(db, settings, job_id=job_id)

    return mcp
