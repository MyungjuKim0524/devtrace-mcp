# contest_seed/

공모전 contest 프로필의 시연 시드(경로 A, ADR-016) 위치.

- 컨테이너 안 경로: `/app/contest_seed/demo_seed.json` (`Dockerfile`의 `DEVTRACE_DEMO_SEED_FILE`).
- `*.json` 시드는 **DevTrace 저장소에 커밋하지 않는다**(`.gitignore`). 프로젝트 오너가 검토한 시드는
  `scripts/export_contest_space.py --seed <시드 경로>`가 배포 번들의 이 폴더에 복사한다.
- 로컬에서 `docker build`로 시험할 때만 검토된 시드를 이 폴더에 `demo_seed.json`으로 둔다.
- 시드가 없으면 서버는 기동하지만 `list_demo_projects`가 비고, 로그에 경고가 남는다.
- 시드 재계산·보강 도구(TC-39·40):
  - `scripts/recompute_demo_seed.py`: LLM 재실행 없이 화자·도구·결정·결정 단위 주장을 현재 규칙으로 재계산
  - `scripts/export_demo_seed_from_db.py`: 로컬 DB 프로젝트를 시드 JSON으로 내보내기
  - `scripts/merge_demo_seeds.py`: 여러 시드 JSON을 ID 충돌 없이 한 시연 프로젝트로 병합
