# SeedVR2 분산 디코더 실험

독립 실행 CLI: `./run.sh input.latent output.mp4 [옵션]`. CPU 점검은 `./run.sh --self-test`, GPU 미사용 계획 출력은 `./run.sh input.latent --plan-only`. Production ComfyUI 노드·HTTP 미등록 실험으로, 정식 Python adapter↔Rust native 경계와 분리.

로컬 기본 설정은 무시 규칙 대상 `runtime/settings.local.json`; 기본 설정 위에 병합. 외부 설정은 `--settings FILE` 또는 `REMOTEWORKER_SEEDVR_SETTINGS`로 주입. CLI 옵션 우선. 런타임·VAE·외부 프로파일 경로는 로컬/외부 설정 또는 `--runtime-root`, `--vae-path`, `--profile-path`로 지정. 미지정 프로파일은 XDG 사용자 캐시에 저장.

실험 Python 선택: `REMOTEWORKER_EXPERIMENT_PYTHON` 우선, 이어 선택 설정의 `controller_python`, 마지막으로 `python3`. GPU 검증 헬퍼는 포함하지 않음. 현재 검증 범위는 CPU 단위 테스트와 GPU 미사용 계획 기능이며, 출력 품질·실제 GPU 호환성은 승인되지 않은 상태.

의존성: controller는 `numpy`, `psutil`, `av`; worker는 Torch와 ComfyUI가 설치된 runtime 필요.
