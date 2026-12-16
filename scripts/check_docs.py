"""Docs claim checker (Day 8) — stdlib only.

Blocks measured-impact claims in README.md until the evidence
files they rest on exist in results/. Also pins the sections and
honesty labels the wrap-up promises: What I learned, Challenges,
synthetic churn labelling, and every live endpoint named.

Exit codes: 0 = docs clean, 1 = a claim or section problem,
2 = docs unreadable.
"""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

REQUIRED_SECTIONS = ["## What I learned", "## Challenges", "## Status"]
REQUIRED_MENTIONS = [
    "/health",
    "/predict",
    "/predict/churn",
    "/models",
    "/prediction-log/summary",
    "/drift-report",
    "synthetic",
]

# (pattern, evidence file that must exist before the claim may appear)
GUARDED_CLAIMS = [
    (
        r"lead time (?:of|was|:)\s*[\d.]+\s*(?:s|sec|seconds|minutes|hours|days)",
        "results/drift-lead-time.json",
    ),
    (
        r"detected (?:drift )?in [\d.]+\s*(?:s|sec|seconds|minutes|hours)",
        "results/drift-lead-time.json",
    ),
    (
        r"saves? [\d.]+\s*%|time saved (?:of|was|:)\s*[\d.]+",
        "results/retrain-timing.json",
    ),
    (r"production accuracy|real[- ]customer accuracy", "results/drift-lead-time.json"),
]


def check(root: Path = ROOT) -> list[str]:
    readme_path = root / "README.md"
    try:
        readme = readme_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise FileNotFoundError(f"cannot read {readme_path}: {exc}") from exc

    problems = []
    for section in REQUIRED_SECTIONS:
        if section not in readme:
            problems.append(f"missing section: {section}")
    lowered = readme.lower()
    for mention in REQUIRED_MENTIONS:
        if mention.lower() not in lowered:
            problems.append(f"missing mention: {mention}")
    for pattern, evidence in GUARDED_CLAIMS:
        if re.search(pattern, lowered) and not (root / evidence).exists():
            problems.append(
                f"unmeasured claim matching /{pattern}/ before {evidence} exists"
            )
    return problems


def main() -> int:
    try:
        problems = check()
    except FileNotFoundError as exc:
        print(f"FAIL {exc}", file=sys.stderr)
        return 2
    if problems:
        for problem in problems:
            print(f"FAIL {problem}", file=sys.stderr)
        return 1
    print("Docs OK: sections present, no unmeasured impact claims.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
