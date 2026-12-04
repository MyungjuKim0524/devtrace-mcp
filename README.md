---
title: DevTrace MCP
emoji: 🔎
colorFrom: gray
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
---

# DevTrace — 공모전 원격 MCP 도구 서버

근거 기반 AI 협업 개발 조사 도구(DevTrace)의 공모전 배포본(MCP 도구 18종)입니다.
결정적 조회·검증·학습 도구(`verify_claim` 원문 인용 대조 포함), 공개 GitHub 등록(저장소 문서·지침 근거 및 커밋/영역 요약 포함),
비공개 로그 제출·삭제(프로젝트 토큰 격리), 블라인드 창 기반 빌더 사건 추출(`get_log_window`·`submit_extracted_events` 및
`finalize_builder_extraction` 결정적 판정, 결정 단위 주장·공개 저장소 교차 확인), Human Review(`submit_review`, 비공개 프로젝트 전용)를 제공합니다.
ADR-022에 따라 공모전 프로필 서버는 LLM을 호출하지 않으며(`DEVTRACE_CONTEST_LLM_ENABLED=false` 기본 비활성), 사건 추출은 빌더 에이전트가 제안하고 서버는 검증·저장·판정만 수행합니다.

- MCP 엔드포인트: `/mcp` (Streamable HTTP), API 키 헤더 필요
- 상태 확인: `GET /api/v1/health`
