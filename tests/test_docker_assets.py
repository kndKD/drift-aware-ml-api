"""Day 7: Docker image, CI docker job, and demo script assets.

Docker itself may not be available where tests run, so these pin
the contract the image must keep (non-root, healthcheck, runtime
deps only, models trained at build) and CI exercises the real
build. The demo script is checked for payload shape and honest
failure against an unreachable service.
"""

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _read(relative: str) -> str:
    return (ROOT / relative).read_text(encoding="utf-8")


def _demo_module():
    spec = importlib.util.spec_from_file_location(
        "demo_requests", ROOT / "scripts" / "demo_requests.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules["demo_requests"] = module
    spec.loader.exec_module(module)
    return module


def test_dockerfile_runs_non_root_with_healthcheck():
    dockerfile = _read("Dockerfile")
    assert "USER appuser" in dockerfile
    assert "HEALTHCHECK" in dockerfile
    assert "/health" in dockerfile
    assert "CMD-SHELL" not in dockerfile
    assert "EXPOSE 8000" in dockerfile


def test_dockerfile_trains_both_models_at_build():
    dockerfile = _read("Dockerfile")
    assert "python train.py" in dockerfile
    assert "python train_churn.py" in dockerfile


def test_runtime_requirements_exclude_reporting_stack():
    lines = _read("ml-api/requirements-runtime.txt").lower().splitlines()
    runtime = "\n".join(
        line for line in lines if line.strip() and not line.startswith("#")
    )
    assert "fastapi==" in runtime
    assert "uvicorn==" in runtime
    assert "scikit-learn==" in runtime
    assert "evidently" not in runtime
    assert "pandas" not in runtime


def test_dockerignore_keeps_local_models_out():
    assert "ml-api/models" in _read(".dockerignore")


def test_ci_has_docker_smoke_job():
    ci = _read(".github/workflows/ci.yml")
    assert "docker build" in ci
    assert "demo_requests.py --seed 20" in ci
    assert "build-and-test:" in ci  # existing jobs kept


def test_demo_payloads_match_api_shapes():
    demo = _demo_module()
    assert len(demo.IRIS_SAMPLE["features"]) == 4
    assert all(value > 0 for value in demo.IRIS_SAMPLE["features"])
    assert set(demo.CHURN_SAMPLE) == {
        "tenure_months",
        "monthly_charges",
        "support_tickets_90d",
        "late_payments_12m",
        "usage_gb_month",
    }


def test_demo_fails_honestly_when_service_unreachable():
    demo = _demo_module()
    assert demo.main(["--base-url", "http://127.0.0.1:9"]) == 1
