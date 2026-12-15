"""Unit tests for K1 Safe-run morning harness thermal, transfer, and duty-cycle gates."""

from pathlib import Path

import pytest

from k1_stereo.apis.k1_safe_harness import (
    GateVerdict,
    K1RunStep,
    SafeHarnessConfig,
    SafeRunPolicy,
    ThermalSnapshot,
    build_validated_plan_summary,
    check_runtime_abort,
    check_start_gate,
    default_morning_plan,
    format_rsync_command,
    format_runner_command,
    validate_transfer_size,
)


def test_reachable_start_gate_allows_warm_idle_cpu_with_cool_gpu() -> None:
    policy: SafeRunPolicy = SafeRunPolicy()
    # K1 idles at 92-95 C CPU and ~82 C GPU after warm-up: start gate MUST allow this!
    warm_idle: ThermalSnapshot = ThermalSnapshot(cpu_max_c=94.2, gpu_max_c=82.8, added_cpu_load=0.15)
    verdict: GateVerdict = check_start_gate(warm_idle, policy)
    assert verdict.ok

    hot_gpu: ThermalSnapshot = ThermalSnapshot(cpu_max_c=94.0, gpu_max_c=86.1, added_cpu_load=0.1)
    assert not check_start_gate(hot_gpu, policy).ok

    busy_cpu: ThermalSnapshot = ThermalSnapshot(cpu_max_c=93.5, gpu_max_c=82.0, added_cpu_load=0.8)
    assert not check_start_gate(busy_cpu, policy).ok


def test_runtime_abort_enforces_97c_cpu_and_92c_gpu() -> None:
    policy: SafeRunPolicy = SafeRunPolicy()
    assert check_runtime_abort(ThermalSnapshot(95.4, 87.2, 1.5), policy).ok
    assert not check_runtime_abort(ThermalSnapshot(97.0, 85.0, 1.5), policy).ok
    assert not check_runtime_abort(ThermalSnapshot(94.0, 92.0, 1.5), policy).ok


def test_policy_forbids_chained_probe_and_excessive_limits() -> None:
    with pytest.raises(ValueError, match="Chaining"):
        SafeRunPolicy(allow_chained_probe=True)
    with pytest.raises(ValueError, match="Abort thresholds"):
        SafeRunPolicy(abort_cpu_max_c=100.0)
    with pytest.raises(ValueError, match="max_run_duration_s"):
        SafeRunPolicy(max_run_duration_s=300)
    with pytest.raises(ValueError, match="reserved"):
        K1RunStep(
            step_id="bad",
            kind="probe_10",
            description="bad core",
            local_context="/tmp/a.bin",
            remote_context="/tmp/a.bin",
            cpus=(0, 4),
        )


def test_transfer_size_and_commands_follow_safe_run_protocol(tmp_path: Path) -> None:
    policy: SafeRunPolicy = SafeRunPolicy()
    small_ctx: Path = tmp_path / "good.bin"
    small_ctx.write_bytes(b"\x00" * 1024)
    assert validate_transfer_size(small_ctx, policy).ok

    big_ctx: Path = tmp_path / "las2m_too_big.bin"
    big_ctx.write_bytes(b"\x00" * (10 * 1000 * 1000))
    assert not validate_transfer_size(big_ctx, policy).ok

    cmd: list[str] = format_rsync_command(str(small_ctx), "booster@192.168.1.86", "/home/booster/ctx/good.bin", policy)
    assert "--bwlimit=1000" in cmd

    steps: list[K1RunStep] = default_morning_plan()
    assert steps[0].kind == "pull_diag"
    probe_cmd: list[str] = format_runner_command(steps[1])
    assert "--max-frames" in probe_cmd and "10" in probe_cmd
    assert "--imagenet" in probe_cmd
    assert "--pipeline" in probe_cmd


def test_build_validated_plan_summary_offline_without_robot(tmp_path: Path) -> None:
    cfg: SafeHarnessConfig = SafeHarnessConfig(
        logs_dir=tmp_path / "logs",
        verify_local_contexts=False,
    )
    summary: dict[str, object] = build_validated_plan_summary(cfg)
    steps: object = summary["steps"]
    assert isinstance(steps, list)
    assert len(steps) == 11
    assert steps[0]["step_id"] == "00_pull_k1diag"
    assert steps[1]["post_transfer_pause_s"] == 60
    assert steps[1]["cooldown_after_s"] == 90
    assert steps[1]["est_npu_ms_profiler_cycles"] == pytest.approx(15.21)
    assert steps[1]["speed_estimate_basis"] == "estimate from profiler cycles"
