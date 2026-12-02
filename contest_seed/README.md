# contest_seed/

공모전 contest 프로필의 시연 시드(경로 A, ADR-016) 위치.

- 컨테이너 안 경로: `/app/contest_seed/demo_seed.json` (`Dockerfile`의 `DEVTRACE_DEMO_SEED_FILE`).
- `*.json` 시드는 **DevTrace 저장소에 커밋하지 않는다**(`.gitignore`). 프로젝트 오너가 검토한 시드는
  `scripts/export_contest_space.py --seed <시드 경로>`가 배포 번들의 이 폴더에 복사한다.
- 로컬에서 `docker build`로 시험할 때만 검토된 시드를 이 폴더에 `demo_seed.json`으로 둔다.
- 시드가 없으면 서버는 기동하지만 `list_demo_projects`가 비고, 로그에 경고가 남는다.
