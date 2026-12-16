from __future__ import annotations

import io
import json
import unittest
from unittest.mock import patch

from remoteworker.prompt import openai_compat


class _Response(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False


def _chat(content):
    return _Response(json.dumps({"choices": [{"message": {"content": content}}]}).encode())


class OpenAIPromptEnhancerTests(unittest.TestCase):
    def test_sends_chat_completion_with_bearer_key_and_returns_text(self) -> None:
        # Given OpenAI 호환 주소·키·모델이 있다
        node = openai_compat.OpenAIPromptEnhancer()
        with patch.object(openai_compat, "urlopen", return_value=_chat("  sunlit courtyard, film grain ")) as call:
            # When 프롬프트를 개선하면
            (out,) = node.run("a courtyard", "https://llm.example/v1/", "m1", "be visual", 30, api_key="k")
        # Then /chat/completions로 시스템·사용자 메시지를 보내고 답의 글만 돌려준다
        request = call.call_args.args[0]
        self.assertEqual("https://llm.example/v1/chat/completions", request.full_url)
        self.assertEqual("Bearer k", request.get_header("Authorization"))
        body = json.loads(request.data)
        self.assertEqual("m1", body["model"])
        self.assertEqual(["system", "user"], [m["role"] for m in body["messages"]])
        self.assertEqual("sunlit courtyard, film grain", out)

    def test_empty_answer_and_missing_model_fail_loudly(self) -> None:
        node = openai_compat.OpenAIPromptEnhancer()
        with self.assertRaisesRegex(ValueError, "model"):
            node.run("a cat", "https://llm.example/v1", " ", "", 30)
        with patch.object(openai_compat, "urlopen", return_value=_chat(None)):
            with self.assertRaisesRegex(RuntimeError, "empty"):
                node.run("a cat", "https://llm.example/v1", "m1", "", 30, api_key="k")


class ServerKindTests(unittest.TestCase):
    def setUp(self) -> None:
        openai_compat._probe_cache.clear()

    def test_bare_domain_is_tried_with_v1_and_models_list_marks_openai(self) -> None:
        # Given 사용자가 도메인만 적었고 /v1/models가 OpenAI 목록을 준다
        listing = _Response(json.dumps({"data": [{"id": "m1"}, {"id": " "}, "x"]}).encode())
        with patch.object(openai_compat, "urlopen", return_value=listing) as call:
            found = openai_compat.list_models("https://llm.example/", "k", 5)
        # Then /v1을 붙인 주소가 base가 되고 이름 있는 모델만 남는다
        self.assertEqual("https://llm.example/v1/models", call.call_args.args[0].full_url)
        self.assertEqual(("https://llm.example/v1", [{"id": "m1"}]), found)

    def test_comfyui_peer_is_not_openai_and_result_is_remembered(self) -> None:
        # Given ComfyUI 피어: /v1/models는 404, /models는 폴더 이름 배열
        from urllib.error import HTTPError

        def answer(request, timeout):
            if request.full_url.endswith("/v1/models"):
                raise HTTPError(request.full_url, 404, "nf", {}, None)
            return _Response(json.dumps(["checkpoints", "loras"]).encode())

        with patch.object(openai_compat, "urlopen", side_effect=answer) as call:
            self.assertIsNone(openai_compat.openai_base("http://127.0.0.1:8188", "", 30))
            self.assertIsNone(openai_compat.openai_base("http://127.0.0.1:8188", "", 30))
        # Then 두 번째 실행은 다시 묻지 않는다
        self.assertEqual(2, call.call_count)

    def test_unreachable_host_stops_after_one_try(self) -> None:
        from urllib.error import URLError

        # Given 이름 풀이가 안 되는 주소 When 판별하면 Then 같은 호스트의 다른 경로는 묻지 않고 연결 문제로 알린다
        with patch.object(openai_compat, "urlopen", side_effect=URLError("Name resolution failed")) as call:
            with self.assertRaisesRegex(openai_compat.ServerUnreachable, "연결하지 못함"):
                openai_compat.list_models("https://nowhere.example", "", 5)
        self.assertEqual(1, call.call_count)

    def test_rejected_key_is_reported_as_key_problem(self) -> None:
        from urllib.error import HTTPError

        def answer(request, timeout):
            raise HTTPError(request.full_url, 401, "no", {}, None)

        with patch.object(openai_compat, "urlopen", side_effect=answer):
            with self.assertRaisesRegex(openai_compat.ApiKeyRejected, "API 키"):
                openai_compat.list_models("https://llm.example/v1", "bad", 5)

    def test_unified_node_runs_openai_model_with_local_system_prompt(self) -> None:
        from remoteworker.prompt import service

        node = service.RemotePromptEnhancer()
        # Given 주소가 OpenAI 호환으로 판별된다
        with (
            patch.object(openai_compat, "openai_base", return_value="https://llm.example/v1"),
            patch.object(openai_compat, "urlopen", return_value=_chat("lit prompt")) as call,
        ):
            (out,) = node.run("a cat", "deepseek-v4.1-flash", "https://llm.example", 30, api_key="k")
        # Then 프로필 칸의 값이 모델 이름으로 /chat/completions에 간다
        body = json.loads(call.call_args.args[0].data)
        self.assertEqual("deepseek-v4.1-flash", body["model"])
        self.assertEqual("lit prompt", out)
        # 모델 이름은 프로필 id 규칙 밖이어도 검증을 통과한다
        self.assertIs(True, service.RemotePromptEnhancer.VALIDATE_INPUTS(profile_id="deepseek-v4.1-flash"))
        self.assertIsNot(True, service.RemotePromptEnhancer.VALIDATE_INPUTS(profile_id="has space"))


if __name__ == "__main__":
    unittest.main()
