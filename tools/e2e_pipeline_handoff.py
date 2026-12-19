"""CPU fixture: native KSampler progress hook and crop/save completion."""

import argparse
import json
import struct
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--server", default="http://127.0.0.1:18491")
parser.add_argument("--log", default="/tmp/pipeline-dev-events.jsonl")
args = parser.parse_args()
base = args.server.rstrip("/")


def req(path, data=None):
    request = urllib.request.Request(
        base + path,
        data=json.dumps(data).encode() if data is not None else None,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=5) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        raise RuntimeError(error.read().decode()[:1800]) from error


def events(ids):
    return [event for line in Path(args.log).read_text().splitlines() if (event := json.loads(line))["prompt"] in ids]


pipeline = req("/remoteworker/preparation")["pipeline"]
assert pipeline["enabled"] and pipeline["capacity"] == 2 and not pipeline["jobs"], pipeline
ids = []
token = uuid.uuid4().hex
for tag, sample_delay, decode_delay in (("A", 0.1, 0.2), ("B", 1.5, 0.1)):
    graph = {
        "fixture": {"class_type": "PipelineCheckpointModel", "inputs": {"tag": token + tag, "delay": sample_delay}},
        "sample": {
            "class_type": "KSampler",
            "inputs": {
                "model": ["fixture", 0],
                "positive": ["fixture", 1],
                "negative": ["fixture", 1],
                "latent_image": ["fixture", 2],
                "seed": 1,
                "steps": 30,
                "cfg": 1.0,
                "sampler_name": "euler",
                "scheduler": "normal",
                "denoise": 1.0,
            },
        },
        "decode": {
            "class_type": "PipelineOutputRemoteDecode",
            "inputs": {"samples": ["sample", 0], "server_url": "http://pipeline-fixture.invalid", "delay": decode_delay},
        },
        "crop": {"class_type": "ImageCrop", "inputs": {"image": ["decode", 0], "width": 8, "height": 8, "x": 4, "y": 4}},
        "save": {"class_type": "SaveImage", "inputs": {"images": ["crop", 0], "filename_prefix": "handoff-" + token + tag}},
    }
    ids.append(req("/prompt", {"prompt": graph, "client_id": "handoff-" + token + tag})["prompt_id"])

end = time.monotonic() + 10
observed = False
while time.monotonic() < end:
    history_a = req("/history/" + ids[0]).get(ids[0])
    if history_a:
        assert history_a["status"]["status_str"] == "success", history_a
        current = events(ids)
        assert any(event["event"] == "sample-start-" + token + "B" for event in current), current
        assert not any(event["event"] == "sample-end-" + token + "B" for event in current), "A completion waited for B sampling"
        observed = True
        break
    time.sleep(0.02)
assert observed, "A never completed at B checkpoint"

while time.monotonic() < end:
    histories = [req("/history/" + prompt).get(prompt) for prompt in ids]
    pipeline = req("/remoteworker/preparation")["pipeline"]
    assert len(pipeline["jobs"]) <= 2, pipeline
    if all(histories) and not pipeline["jobs"]:
        break
    time.sleep(0.02)
else:
    raise AssertionError("Pipeline did not drain")

for prompt, history in zip(ids, histories, strict=True):
    assert history["prompt"][1] == prompt, history
    assert history["status"]["status_str"] == "success", history
    assert list(history["outputs"]) == ["save"], history["outputs"]
    images = history["outputs"]["save"]["images"]
    assert len(images) == 1 and images[0]["type"] == "output", images
    assert images[0]["filename"].endswith("_00001_.png"), "Final image saved more than once"
    query = urllib.parse.urlencode({key: images[0][key] for key in ("filename", "subfolder", "type")})
    with urllib.request.urlopen(base + "/view?" + query, timeout=5) as response:
        png = response.read()
    assert png.startswith(b"\x89PNG\r\n\x1a\n") and struct.unpack(">II", png[16:24]) == (8, 8), "Native crop/save output mismatch"

current = events(ids)
a_decode_end = next(event["at"] for event in current if event["prompt"] == ids[0] and event["event"] == "decode-end")
b_sample_start = next(event["at"] for event in current if event["event"] == "sample-start-" + token + "B")
b_sample_end = next(event["at"] for event in current if event["event"] == "sample-end-" + token + "B")
assert b_sample_start < a_decode_end < b_sample_end, current
assert pipeline["local_prompt_id"] is None and not pipeline["jobs"], pipeline
print("PASS A native crop/save and success history precede B sampling end; original IDs, one PNG each, capacity 2, idle")
