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
LLM을 호출하지 않는 결정적 조회·검증 도구만 노출합니다.

- MCP 엔드포인트: `/mcp` (Streamable HTTP), API 키 헤더 필요
- 상태 확인: `GET /api/v1/health`
