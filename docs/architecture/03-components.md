# C3 · RemoteWorker 컴포넌트

```mermaid
flowchart TB
    UI["브라우저 · 노드 조작·소켓·상태 표시"]
    Adapter["Python adapter · Comfy 등록·HTTP·PyTorch·native GPU 호출"]
    subgraph Native["Rust 모듈러 모놀리스 · 단일 _native 확장"]
        Boundary["Protocol / Boundary · 입력·peer·artifact 계약"]
        Encoders["Encoders · conditioning·Qwen·MiniMax·prompt"]
        Profiles["Profiles · 스키마·조회·변경 규칙"]
        Execution["Execution · 큐 계획·상태 전이·취소·gate"]
        Cache["Cache · byte LRU·일회 handoff·weak 모델 참조"]
        Lifecycle["Model lifecycle · 재사용·메모리 기준·선택 해제"]
        VAE["VAE · 전송·웜업·공유 발행·완료 확인·결합"]
        Encoders --> Boundary
        Encoders --> Cache
        Execution --> Cache
        VAE --> Boundary
        Encoders --> Lifecycle
        VAE --> Lifecycle
        Encoders --> Profiles
    end
    UI -->|동일 origin| Adapter
    Adapter --> Native
    Native -->|IO·텐서 연산 callback| Adapter
    Adapter --> Peer["peer ComfyUI / 공유 저장소"]
```

## 실행·실패 계약

- 호출 측·peer 각각의 ComfyUI 프로세스 내부 native 모듈 로드
- 조건 전송: 전용 저장 노드·요청별 artifact 필드 사용, ComfyUI 기본 저장 노드와 분리
- 검증된 ID·정책·미디어 종류·슬롯 단계의 Rust 타입 소유 · 외부 입력의 런타임 검증 후 구성
- Python 예외의 FFI 전달 · 실패 시 해당 prompt 취소 · 업로드 성공분의 요청별 정리
- 공유 파일 원자 발행·검증: [shared-video](../contracts/shared-video.md)
- Rust 공개 FFI 등록은 각 책임 모듈의 facade 소유. 내부는 입력 정책·peer IO, 모델별 실행, 모델 수명, gate·슬롯·해석·handoff·재사용으로 분리.
- native 바이너리 필수
- 모델 수명: `model_lifecycle`의 기본값·해제 계획 · Python adapter의 대상 모델 해제 · ComfyUI 메모리 압력 퇴거 재사용
- 이벤트 adapter: 원래 Comfy 전송 선행·문자열 상태의 native 관찰·binary 미리보기 분리 · [C4](04-code.md#준비파이프라인)
- 프로세스 종료 수명주기: [pipeline](../contracts/pipeline.md) · [native-runtime](../contracts/native-runtime.md)

## 도메인 계약

- [준비·메모리](../contracts/preparation.md)
- [파이프라인·원래 작업 미리보기](../contracts/pipeline.md)
- [공유 latent·영상·텐서](../contracts/shared-video.md)
- [파일 결합·최종화](../contracts/file-finalization.md)
- [노드 경험](../contracts/node-experience.md)
- [C4 코드 라우팅](04-code.md)
