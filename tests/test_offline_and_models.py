"""Tests for offline-first connectivity, local model manager, lazy loading, and CPU benchmark."""
from __future__ import annotations

from pathlib import Path

from abid_kyc_studio.core.network import check_connectivity
from abid_kyc_studio.core.system_info import get_system_memory_status
from abid_kyc_studio.imaging.model_manager import LocalModelManager
from abid_kyc_studio.imaging.quality_ai import (
    benchmark_local_ai,
    get_loaded_model_count,
    unload_cached_models,
)


def test_force_offline_mode_status() -> None:
    status = check_connectivity(force_offline=True)
    assert not status.online
    assert status.forced_offline
    assert "OFFLINE" in status.status_label


def test_local_model_manager_discovery_and_cache(tmp_path: Path) -> None:
    cache_dir = tmp_path / "models"
    bundle_dir = tmp_path / "bundle_models"
    cache_dir.mkdir()
    bundle_dir.mkdir()

    # Simulate a bundled lightweight model and a custom cached .onnx model
    (bundle_dir / "face_detection_yunet_2023mar.onnx").write_bytes(b"ONNX" * 512)
    (cache_dir / "custom_detector.onnx").write_bytes(b"ONNX" * 256)

    mgr = LocalModelManager(models_dir=cache_dir, bundle_models_dir=bundle_dir)
    models = mgr.list_models()
    by_key = {m.spec.key: m for m in models}

    assert by_key["yunet_face_onnx"].installed
    assert by_key["yunet_face_onnx"].source == "Bundled (Installer)"
    assert "custom_custom_detector" in by_key
    assert mgr.get_total_cached_size_mb() > 0.0
    assert len(mgr.get_available_onnx_paths()) == 2


def test_lazy_loading_benchmark_and_ram_check() -> None:
    unload_cached_models()
    assert get_loaded_model_count() == 0

    mem = get_system_memory_status()
    assert mem.total_ram_mb > 0
    assert mem.tier_label != ""

    bench = benchmark_local_ai(iterations=2, low_ram_mode=True, max_inference_threads=2)
    assert bench.iterations == 2
    assert bench.avg_latency_ms > 0.0
    assert bench.throughput_fps > 0.0
    assert "CPUExecutionProvider" in bench.execution_provider

    unload_cached_models()
    assert get_loaded_model_count() == 0
