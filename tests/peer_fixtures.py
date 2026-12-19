"""원격 모델 수명 API의 독립적인 peer 계약 데이터."""


def release_capability():
    return {
        "input": {
            "required": {"anything": ["*"]},
            "optional": {
                "clip": ["CLIP"],
                "vae": ["VAE"],
                "audio_vae": ["VAE"],
                "release_cpu_cache": ["BOOLEAN"],
            },
        },
        "output": ["*"],
    }
