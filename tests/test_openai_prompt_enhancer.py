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


if __name__ == "__main__":
    unittest.main()
