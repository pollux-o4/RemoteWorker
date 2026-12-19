"""Run the suite without this machine's RemoteWorker settings (~/.config/remoteworker/defaults.json).

discover는 파일 이름 순으로 가져오므로 이 모듈이 remoteworker보다 먼저 설정을 비운다.
"""

from __future__ import annotations

import os
import sys
import unittest

_LOADED_BEFORE_ISOLATION = "remoteworker.defaults" in sys.modules
os.environ["REMOTEWORKER_CONFIG"] = ""


class ConfigIsolationTests(unittest.TestCase):
    def test_suite_ignores_machine_local_settings(self) -> None:
        # Given 테스트 묶음 When 설정을 읽으면 Then 이 PC의 로컬 설정이 섞이지 않는다
        self.assertFalse(_LOADED_BEFORE_ISOLATION, "remoteworker가 설정 격리보다 먼저 로드됨")
        from remoteworker.defaults import LOCAL_SETTINGS

        self.assertEqual({}, LOCAL_SETTINGS)


if __name__ == "__main__":
    unittest.main()
