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

근거 기반 AI 협업 개발 조사 도구(DevTrace)의 공모전 배포본(MCP 도구 25종)입니다.
결정적 조회·원문 인용 검증·구조·기준 커밋 파일 읽기(`read_repo_file`)·학습 질문(가정 변경 `what_if` 포함)·소크라테스식 학습 세션(시작·답변·조회·삭제),
공개 GitHub 등록(저장소 문서·지침 근거 및 커밋/영역 요약 포함),
비공개 로그 제출·삭제(프로젝트 토큰 격리), 블라인드 창 기반 빌더 사건 추출 및 결정적 판정(실행 기록 `include_trace`·검토 대기 `needs_review`),
비공개 프로젝트 전용 Human Review, 로컬 웹 가져오기용 비공개 프로젝트 읽기 전용 내보내기(`export_private_project`)를 제공합니다.
ADR-022에 따라 공모전 프로필 서버는 LLM을 호출하지 않으며(서버 LLM 기능 스위치 기본 비활성), 사건 추출은 빌더 에이전트가 제안하고 서버는 검증·저장·판정만 수행합니다.

- MCP 엔드포인트: `/mcp` (Streamable HTTP), API 키 헤더 필요
- 상태 확인: `GET /api/v1/health`
