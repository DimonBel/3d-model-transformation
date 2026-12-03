"""Profiling: the meter measures something real and stats.json has the contract fields."""

from __future__ import annotations

import json
import time

from obj3d.profiling.meter import Meter, gpu_snapshot
from obj3d.profiling.stats import build_stats, write_stats


def test_meter_measures_wall_time_and_rss() -> None:
    with Meter(interval_s=0.05) as meter:
        time.sleep(0.15)
    payload = meter.as_dict()
    assert payload["runtime_s"] >= 0.1
    assert payload["peak_rss_mb"] and payload["peak_rss_mb"] > 10
    assert payload["gpu"]["sampler"] in {"nvidia-smi", "torch", "none"}
    assert payload["gpu"]["samples"] >= 1


def test_stats_payload_has_every_contract_field(tmp_path) -> None:
    with Meter(interval_s=0.05) as meter:
        time.sleep(0.05)
    payload = build_stats(
        stage="ingest",
        status="ok",
        meter=meter,
        counters={"used": 3},
        views_used=["b.jpg", "a.jpg"],
        views_excluded=["c.jpg"],
        run_id="run-1",
        cache_key="sha256:abc",
        config_hash="sha256:def",
    )
    for key in (
        "schema_version",
        "stage",
        "run_id",
        "status",
        "started_at",
        "finished_at",
        "runtime_s",
        "peak_rss_mb",
        "peak_vram_mb",
        "peak_cpu_pct",
        "peak_gpu_util_pct",
        "gpu",
        "counters",
        "views_used",
        "views_excluded",
        "cache_key",
        "skipped",
        "config_hash",
        "versions",
        "errors",
    ):
        assert key in payload, key
    assert payload["views_used"] == ["a.jpg", "b.jpg"]  # sorted, for stable diffs
    path = write_stats(tmp_path / "stats.json", payload)
    assert json.loads(path.read_text(encoding="utf-8"))["stage"] == "ingest"


def test_gpu_snapshot_reports_torch_when_available() -> None:
    info = gpu_snapshot()
    assert "torch" in info or "torch_error" in info
    if info.get("torch_cuda_available"):
        assert info["device_name"]
        assert info["total_memory_mb"] > 3500
