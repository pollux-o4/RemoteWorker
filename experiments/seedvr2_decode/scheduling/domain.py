from dataclasses import dataclass


@dataclass
class Task:
    id: str
    core: tuple[int, int, int, int]
    region: tuple[int, int, int, int]
    frames: int

    def to_dict(self) -> dict:
        return {"id": self.id, "core": list(self.core), "region": list(self.region), "frames": self.frames}


@dataclass
class Device:
    backend: str
    key: str
    max_pixels: int
    speed: float
    samples: int = 0
