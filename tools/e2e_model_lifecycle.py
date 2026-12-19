"""실제 peer의 인코딩·디코딩 교대와 선택 해제 후 로더 캐시 보존 검사."""

from __future__ import annotations

import argparse
import sys
import time
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from remoteworker.core.protocol import DEFAULT_PEER_MEMORY_POLICY, ClipSelection
from remoteworker.core.transport import HttpComfyApi
from remoteworker.qwen import service as qwen
from remoteworker.vae.schema import DECODE_DEFAULTS
from remoteworker.vae.service import execute_decode


class RecordingPeer(HttpComfyApi):
    def submit(self, workflow):
        self.workflow = workflow
        self.prompt_id = super().submit(workflow)
        return self.prompt_id

    def wait_for_history(self, prompt_id):
        history = super().wait_for_history(prompt_id)
        self.completed = history[prompt_id]
        return history

    def cached_nodes(self):
        return {node for event, data in self.completed["status"]["messages"] if event == "execution_cached" for node in data["nodes"]}


def verify(peer_url, clip_name, vae_name):
    peer = RecordingPeer(peer_url, 600)
    for node, field in (("RemoteQwenImage21", "peer_memory_policy"), ("RemoteVAEDecode", "memory_policy"), ("RemoteVAEVideo", "memory_policy")):
        inputs = peer.require_node(node)["input"]
        assert field not in inputs["required"], f"{node}가 기본 정책 생략을 허용하지 않습니다."
        assert inputs["optional"][field][1]["default"] == DEFAULT_PEER_MEMORY_POLICY

    def encode(label, policy=None):
        options = {} if policy is None else {"peer_memory_policy": policy}
        started = time.monotonic()
        blobs = qwen.execute(
            clip=ClipSelection(clip_name, "qwen_image", "default"),
            vae_name=vae_name,
            prompt=f"A portrait of a person wearing a {label} linen shirt.",
            negative_prompt="",
            resolution=64,
            negative_vision=False,
            frames=[],
            request_id=uuid.uuid4().hex,
            api=peer,
            **options,
        )
        cached = peer.cached_nodes()
        print(f"{label}: {time.monotonic() - started:.2f}s cached={sorted(cached)}", flush=True)
        return qwen._decode(*blobs)[2], cached

    assert DEFAULT_PEER_MEMORY_POLICY == "keep"
    samples, _ = encode("blue")
    assert "cleanup" not in peer.workflow
    image = execute_decode(
        peer,
        samples=samples,
        vae_name=vae_name,
        kind="image",
        options=DECODE_DEFAULTS,
        memory_policy=DEFAULT_PEER_MEMORY_POLICY,
    )
    assert tuple(image.shape[:3]) == (1, 64, 64) and image.shape[3] in (3, 4), image.shape
    assert "cleanup" not in peer.workflow

    _, cached = encode("green")
    assert {"clip", "vae"} <= cached, "인코딩·디코딩 교대 후 로더가 재사용되지 않았습니다."
    encode("red", "release_after_result")
    cleanup = peer.workflow["cleanup"]
    assert cleanup["class_type"] == "RemoteModelRelease"
    assert cleanup["inputs"] == {
        "anything": ["save_latent", 0],
        "clip": ["clip", 0],
        "vae": ["vae", 0],
    }
    _, cached = encode("white")
    assert {"clip", "vae"} <= cached, "선택 해제가 로더 실행 캐시를 초기화했습니다."
    print("PASS: 기본 재사용·실제 디코딩·선택 해제 후 실행 캐시 보존", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--peer", required=True)
    parser.add_argument("--clip", required=True)
    parser.add_argument("--vae", required=True)
    args = parser.parse_args()
    verify(args.peer, args.clip, args.vae)
