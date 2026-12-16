"""커밋 메시지 규칙 SSoT: commit-msg 훅이 이 모듈 하나로 검사한다.

- 제목: `type(scope): 명사형 한국어 설명` (서술형 어미 금지)
- 사용자에게 보이는 변경(feat·fix·perf)은 본문에 `Closes: #N`·`Refs: #N`·`Issue: none` 중 하나
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

TYPES = "feat|fix|docs|style|refactor|test|chore|ci|build|perf|release"
EXEMPT = re.compile(r"^(Merge |Revert |fixup! |squash! |merge: |release: RemoteWorker \d+\.\d+\.\d+$|build\(deps(-dev)?\): )")
SUBJECT = re.compile(rf"^({TYPES})(\([a-z0-9-]+\))?!?: \S.*[가-힣]")
DECLARATIVE_ENDING = re.compile(r"(다|니다|어요|아요|해요|세요|까요)\.?\s*$")
NEEDS_ISSUE = re.compile(r"^(feat|fix|perf)(\([a-z0-9-]+\))?!?: ")
ISSUE_TRAILER = re.compile(r"^((Closes|Refs): #\d+|Issue: none)\s*$", re.M)


def message_errors(message: str) -> list[str]:
    """규칙 위반 사유 목록. 비어 있으면 통과."""
    lines = [line for line in message.splitlines() if not line.startswith("#")]
    subject = lines[0] if lines else ""
    if EXEMPT.match(subject):
        return []
    errors = []
    if not SUBJECT.match(subject) or DECLARATIVE_ENDING.search(subject):
        errors.append(f"제목 형식: type(scope): 명사형 한국어 설명 (예: fix(transport): 토큰 헤더 누락 수정) · 현재: {subject}")
    if NEEDS_ISSUE.match(subject) and not ISSUE_TRAILER.search("\n".join(lines)):
        errors.append("feat·fix·perf 본문에 `Closes: #N`·`Refs: #N`·`Issue: none` 중 하나 필요")
    return errors


def main(argv: list[str]) -> int:
    if len(argv) != 2 or argv[0] != "--message-file":
        print("사용법: commit_policy.py --message-file <파일>", file=sys.stderr)
        return 2
    errors = message_errors(Path(argv[1]).read_text(encoding="utf-8"))
    for error in errors:
        print(f"커밋 메시지: {error}", file=sys.stderr)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
