import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from commit_policy import message_errors  # noqa: E402


class CommitPolicyTests(unittest.TestCase):
    def test_accepts_korean_noun_subject_with_issue_trailer(self):
        self.assertEqual(message_errors("fix(transport): 토큰 헤더 누락 수정\n\nIssue: none\n"), [])
        self.assertEqual(message_errors("feat: 자원 추가 반영\n\nCloses: #12"), [])
        self.assertEqual(message_errors("docs(spec): 계약 정리"), [])

    def test_rejects_bad_subjects(self):
        for subject in ("fix: stop releases VM", "update stuff", "docs: 규칙을 정리했다", "Fix(transport): 수정"):
            with self.subTest(subject=subject):
                self.assertTrue(message_errors(subject)[0].startswith("제목 형식"))

    def test_user_visible_change_requires_issue_trailer(self):
        errors = message_errors("perf: 다운로드 병렬화")
        self.assertEqual(len(errors), 1)
        self.assertIn("Issue: none", errors[0])

    def test_exempts_git_generated_subjects_and_ignores_comments(self):
        for message in ("Merge branch 'main' into dev", "merge: transport 통합", "fixup! fix: x", 'Revert "x"'):
            with self.subTest(message=message):
                self.assertEqual(message_errors(message), [])
        self.assertEqual(message_errors("# 주석\nchore: 훅 추가\n# Issue"), [])


if __name__ == "__main__":
    unittest.main()
