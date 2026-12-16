"""Minimal dependency-free Gherkin parser and step runner."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

ARG_RE = re.compile(r'"([^"]*)"')


@dataclass
class Step:
    keyword: str
    text: str
    args: tuple[str, ...] = ()


@dataclass
class Scenario:
    name: str
    tags: tuple[str, ...] = ()
    steps: list[Step] = field(default_factory=list)


def parse_feature(path: Path) -> list[Scenario]:
    scenarios: list[Scenario] = []
    pending_tags: list[str] = []
    current: Scenario | None = None

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or line.startswith("Feature:"):
            continue
        if line.startswith("@"):
            pending_tags.extend(t.lstrip("@") for t in line.split() if t.startswith("@"))
            continue
        if line.startswith("Scenario:"):
            name = line[len("Scenario:") :].strip()
            current = Scenario(name=name, tags=tuple(pending_tags))
            pending_tags = []
            scenarios.append(current)
            continue
        for kw in ("Given", "When", "Then", "And"):
            if line.startswith(kw + " "):
                if current is None:
                    raise ValueError(f"Step outside Scenario: {line}")
                text = line[len(kw) + 1 :].strip()
                args = tuple(ARG_RE.findall(text))
                current.steps.append(Step(keyword=kw, text=text, args=args))
                break
    return scenarios


def run_scenario(
    scenario: Scenario,
    steps: list[tuple[re.Pattern[str], Callable[..., None]]],
    ctx: object,
) -> None:
    for step in scenario.steps:
        matched = False
        for pattern, fn in steps:
            m = pattern.fullmatch(step.text)
            if m:
                fn(ctx, *m.groups())
                matched = True
                break
        if not matched:
            raise AssertionError(f"Undefined Gherkin step in '{scenario.name}': {step.text}")
