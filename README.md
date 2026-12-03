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

근거 기반 AI 협업 개발 조사 도구(DevTrace)의 공모전 배포본입니다.
결정적 조회·검증·학습 도구, 공개 GitHub 등록(저장소 문서·지침 근거 및 커밋/영역 요약 포함),
비공개 로그 제출·삭제(프로젝트 토큰 격리), Human Review(`submit_review`, 비공개 프로젝트 전용) 도구와
비공개 로그 서버 LLM 조사 도구(기능 스위치 기본 꺼짐, 동의·일일 상한 필수)를 노출합니다.

- MCP 엔드포인트: `/mcp` (Streamable HTTP), API 키 헤더 필요
- 상태 확인: `GET /api/v1/health`
