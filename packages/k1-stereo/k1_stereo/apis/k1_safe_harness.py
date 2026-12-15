"""Safe-run K1 morning benchmark harness enforcing thermal, transfer, and duty-cycle gates.

CRITICAL SAFETY BOUNDARY: INFERENCE ONLY. Never starts, stops, restarts, or touches
Booster motion, locomotion, joint, motor, controller, ROS, or agent services.
Robot remains in damping mode; CPU cores 4 and 5 are never pinned.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import orjson
from serde import serde

FORBIDDEN_CORES: frozenset[int] = frozenset({4, 5})


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class SafeRunPolicy:
    """Enforced thermal, transfer, and duty-cycle limits for Booster K1 runs."""

    start_gpu_max_c: float = 85.0
    """Reachable GPU start temperature ceiling in Celsius (CPU idles 92-95 C after warm-up)."""
    start_added_cpu_load_max: float = 0.5
    """Maximum additional 1-min load average above Booster baseline before starting a step."""
    abort_cpu_max_c: float = 97.0
    """Hard abort ceiling for any CPU thermal zone in Celsius."""
    abort_gpu_max_c: float = 92.0
    """Hard abort ceiling for any GPU thermal zone in Celsius."""
    max_transfer_mb: float = 9.5
    """Maximum single context binary size in MB for rsync transfers."""
    rsync_bwlimit_kbps: int = 1000
    """Bandwidth cap passed to rsync --bwlimit in KB/s."""
    post_transfer_pause_s: int = 60
    """Mandatory idle wait after every transfer before launching any run."""
    between_run_cooldown_s: int = 90
    """Mandatory cool-down interval between consecutive runs (never chain probe -> heavy)."""
    max_run_duration_s: int = 120
    """Hard wall-clock cap per individual inference run in seconds."""
    allow_chained_probe: bool = False
    """Must stay False: a 10-frame probe must never be chained directly into a heavy run."""

    def __post_init__(self) -> None:
        if self.allow_chained_probe:
            raise ValueError("Chaining a probe into a heavy run is forbidden by the K1 Safe-run protocol")
        if self.start_gpu_max_c >= self.abort_gpu_max_c:
            raise ValueError("start_gpu_max_c must be strictly below abort_gpu_max_c")
        if self.abort_cpu_max_c > 97.0 or self.abort_gpu_max_c > 92.0:
            raise ValueError("Abort thresholds cannot exceed 97.0 C CPU / 92.0 C GPU")
        if self.post_transfer_pause_s < 60 or self.between_run_cooldown_s < 60:
            raise ValueError("Transfer pause and cool-down must each be at least 60 s")
        if not 1 <= self.max_run_duration_s <= 120:
            raise ValueError("max_run_duration_s must be in [1, 120]")
        if self.rsync_bwlimit_kbps <= 0 or self.rsync_bwlimit_kbps > 1000:
            raise ValueError("rsync_bwlimit_kbps must be in (0, 1000]")


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class ThermalSnapshot:
    """One K1 thermal and load sample read from thermal_zone* / ~/k1diag/state.log."""

    cpu_max_c: float
    """Hottest CPU thermal zone temperature in Celsius."""
    gpu_max_c: float
    """Hottest GPU thermal zone temperature in Celsius."""
    added_cpu_load: float
    """Observed 1-min load average minus baseline idle robot load."""


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class GateVerdict:
    """Result of checking a thermal snapshot against SafeRunPolicy."""

    ok: bool
    """True when the check passes."""
    reason: str
    """Human-readable pass or failure explanation."""


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class K1RunStep:
    """Single non-chained step in the morning K1 validation plan."""

    step_id: str
    """Short unique identifier used for log filenames under logs/."""
    kind: Literal["pull_diag", "probe_10", "replay_concurrent", "live_concurrent"]
    """Step type; probe_10 and heavy runs are always separate cooled steps."""
    description: str
    """Human-readable summary of expected quality and role."""
    local_context: str | None
    """Path to the local HTP v73 context binary on pablo-dl-server, if applicable."""
    remote_context: str | None
    """Destination path on K1 under ~/k1-stereo/ctx/."""
    power_profile: Literal["burst", "high", "balanced", "power_saver"] = "burst"
    """HTP power profile passed to k1_stereo_qnn_v4."""
    target_fps: int | None = None
    """Optional replay pacing target in FPS (e.g., 60 for SVS duty-cycle test)."""
    cpus: tuple[int, ...] = (0, 1, 2)
    """CPU affinity list for k1_stereo_qnn_v4 (must never include cores 4 or 5)."""
    threads: int = 2
    """OpenMP worker thread count for k1_stereo_qnn_v4."""
    expected_run_s: int = 20
    """Estimated wall duration of the run itself in seconds."""
    est_npu_ms_profiler_cycles: float | None = None
    """Estimate from profiler cycles (calibrated against K1 HW 15.13 ms / 3.35 ms anchors), to verify on K1."""

    def __post_init__(self) -> None:
        forbidden: set[int] = set(self.cpus) & set(FORBIDDEN_CORES)
        if forbidden:
            raise ValueError(f"CPU cores {sorted(forbidden)} are reserved for Booster services")
        if self.expected_run_s <= 0 or self.expected_run_s > 120:
            raise ValueError("expected_run_s must be in (0, 120]")


@dataclass(frozen=True, slots=True)
class SafeHarnessConfig:
    """CLI configuration for inspecting or exporting the K1 morning safe-run plan."""

    k1_host: str = "booster@192.168.1.86"
    """K1 SSH target (never contacted in dry-run mode)."""
    logs_dir: Path = Path("logs")
    """Directory where per-step stdout and thermal guard logs are written."""
    plan_json_out: Path | None = None
    """Optional path to write the validated plan and shell commands as JSON."""
    verify_local_contexts: bool = True
    """Verify local context binary existence and <= 9.5 MB size limit."""


def check_start_gate(snapshot: ThermalSnapshot, policy: SafeRunPolicy) -> GateVerdict:
    """Verify the reachable K1 start gate (GPU temp + added load, NOT 90 C CPU)."""
    if snapshot.cpu_max_c >= policy.abort_cpu_max_c:
        return GateVerdict(False, f"CPU {snapshot.cpu_max_c:.1f} C >= abort {policy.abort_cpu_max_c:.1f} C")
    if snapshot.gpu_max_c > policy.start_gpu_max_c:
        return GateVerdict(False, f"GPU {snapshot.gpu_max_c:.1f} C > start gate {policy.start_gpu_max_c:.1f} C")
    if snapshot.added_cpu_load > policy.start_added_cpu_load_max:
        return GateVerdict(
            False,
            f"Added CPU load {snapshot.added_cpu_load:.2f} > gate {policy.start_added_cpu_load_max:.2f}",
        )
    return GateVerdict(
        True,
        f"Start gate PASS (GPU {snapshot.gpu_max_c:.1f} C <= {policy.start_gpu_max_c:.1f} C, "
        f"added load {snapshot.added_cpu_load:.2f}, CPU {snapshot.cpu_max_c:.1f} C)",
    )


def check_runtime_abort(snapshot: ThermalSnapshot, policy: SafeRunPolicy) -> GateVerdict:
    """Return ok=False when a live run must be aborted immediately for thermal safety."""
    if snapshot.cpu_max_c >= policy.abort_cpu_max_c:
        return GateVerdict(False, f"ABORT: CPU {snapshot.cpu_max_c:.1f} C >= {policy.abort_cpu_max_c:.1f} C")
    if snapshot.gpu_max_c >= policy.abort_gpu_max_c:
        return GateVerdict(False, f"ABORT: GPU {snapshot.gpu_max_c:.1f} C >= {policy.abort_gpu_max_c:.1f} C")
    return GateVerdict(True, f"OK (CPU {snapshot.cpu_max_c:.1f} C, GPU {snapshot.gpu_max_c:.1f} C)")


def validate_transfer_size(context_path: Path, policy: SafeRunPolicy) -> GateVerdict:
    """Verify a context binary exists locally and respects the transfer size ceiling."""
    if not context_path.exists():
        return GateVerdict(False, f"Missing context binary: {context_path}")
    size_mb: float = context_path.stat().st_size / 1e6
    if size_mb > policy.max_transfer_mb:
        return GateVerdict(False, f"{context_path.name} is {size_mb:.2f} MB > {policy.max_transfer_mb:.2f} MB limit")
    return GateVerdict(True, f"{context_path.name} size {size_mb:.2f} MB <= {policy.max_transfer_mb:.2f} MB")


def format_rsync_command(local_path: str, remote_host: str, remote_path: str, policy: SafeRunPolicy) -> list[str]:
    """Build the rate-limited rsync command for one context file."""
    return [
        "rsync",
        "-az",
        f"--bwlimit={policy.rsync_bwlimit_kbps}",
        local_path,
        f"{remote_host}:{remote_path}",
    ]


def format_runner_command(step: K1RunStep) -> list[str]:
    """Build the on-device k1_stereo_qnn_v4 command for a single step."""
    if step.remote_context is None:
        raise ValueError(f"Step {step.step_id} has no remote_context")
    cpu_csv: str = ",".join(str(c) for c in step.cpus)
    cmd: list[str] = [
        "/home/booster/k1-stereo/bin/k1_stereo_qnn_v4",
        "--context",
        step.remote_context,
        "--clip",
        "/home/booster/k1-stereo/daytime_k1.clip",
        "--pipeline",
        "--imagenet",
        "--cpus",
        cpu_csv,
        "--threads",
        str(step.threads),
        "--power-profile",
        step.power_profile,
    ]
    if step.kind == "probe_10":
        cmd.extend(["--max-frames", "10"])
    if step.target_fps is not None:
        cmd.extend(["--target-fps", str(step.target_fps)])
    return cmd


def default_morning_plan() -> list[K1RunStep]:
    """Return the priority-ordered, non-chained K1 morning validation steps."""
    base: str = "/home/pablo/work/k1-stereo"
    return [
        K1RunStep(
            step_id="00_pull_k1diag",
            kind="pull_diag",
            description="Pull ~/k1diag/state.log & kmsg.log up to 22:48 hang before any new run",
            local_context=None,
            remote_context=None,
            expected_run_s=10,
        ),
        K1RunStep(
            step_id="01a_head16_544_stand75_probe10",
            kind="probe_10",
            description="10-frame cool probe: LAS2-S 544x448 head16 zero-shot (4.88 cm VIO HTP sim; est. 15.21 ms from profiler cycles)",
            local_context=f"{base}/las2s_perchan_sqnr_suite/build_stock_544_pc_sqnr_head16_cal_stand75/ctx/stock_544_pc_sqnr_head16_cal_stand75.bin",
            remote_context="/home/booster/k1-stereo/ctx/stock_544_pc_sqnr_head16_cal_stand75.bin",
            expected_run_s=5,
            est_npu_ms_profiler_cycles=15.21,
        ),
        K1RunStep(
            step_id="01b_head16_544_stand75_concurrent",
            kind="replay_concurrent",
            description="668-frame concurrent SLAM+depth replay: LAS2-S 544x448 head16 zero-shot (4.88 cm VIO; est. 15.21 ms / 65.7 fps raw HTP)",
            local_context=f"{base}/las2s_perchan_sqnr_suite/build_stock_544_pc_sqnr_head16_cal_stand75/ctx/stock_544_pc_sqnr_head16_cal_stand75.bin",
            remote_context="/home/booster/k1-stereo/ctx/stock_544_pc_sqnr_head16_cal_stand75.bin",
            expected_run_s=15,
            est_npu_ms_profiler_cycles=15.21,
        ),
        K1RunStep(
            step_id="02a_head16_544_ta20_probe10",
            kind="probe_10",
            description="10-frame cool probe: LAS2-S 544x448 head16 zero-K1 ta20 (5.24 cm VIO, 94.6% FFS; est. 15.27 ms)",
            local_context=f"{base}/las2s_perchan_head16/build_stock_544_pc_sqnr_cle_head16_ta20/ctx/stock_544_pc_sqnr_cle_head16_ta20.bin",
            remote_context="/home/booster/k1-stereo/ctx/stock_544_pc_sqnr_cle_head16_ta20.bin",
            expected_run_s=5,
            est_npu_ms_profiler_cycles=15.27,
        ),
        K1RunStep(
            step_id="02b_head16_544_ta20_concurrent",
            kind="replay_concurrent",
            description="668-frame concurrent SLAM+depth replay: LAS2-S 544x448 head16 zero-K1 ta20 (5.24 cm; est. 15.27 ms / 65.5 fps raw HTP)",
            local_context=f"{base}/las2s_perchan_head16/build_stock_544_pc_sqnr_cle_head16_ta20/ctx/stock_544_pc_sqnr_cle_head16_ta20.bin",
            remote_context="/home/booster/k1-stereo/ctx/stock_544_pc_sqnr_cle_head16_ta20.bin",
            expected_run_s=15,
            est_npu_ms_profiler_cycles=15.27,
        ),
        K1RunStep(
            step_id="03a_head16_448x352_probe10",
            kind="probe_10",
            description="10-frame cool probe: Branch B LAS2-S 448x352 head16 (5.98 cm VIO; est. 9.92 ms / 100.8 fps raw HTP from profiler cycles)",
            local_context=f"{base}/las2s_perchan_sqnr_suite/build_stock_448x352_pc_sqnr_head16_ta20/ctx/stock_448x352_pc_sqnr_head16_ta20.bin",
            remote_context="/home/booster/k1-stereo/ctx/stock_448x352_pc_sqnr_head16_ta20.bin",
            expected_run_s=4,
            est_npu_ms_profiler_cycles=9.92,
        ),
        K1RunStep(
            step_id="03b_head16_448x352_concurrent",
            kind="replay_concurrent",
            description="668-frame concurrent replay: Branch B LAS2-S 448x352 head16 (5.98 cm VIO; est. 9.92 ms burst, balanced @ 60 fps test)",
            local_context=f"{base}/las2s_perchan_sqnr_suite/build_stock_448x352_pc_sqnr_head16_ta20/ctx/stock_448x352_pc_sqnr_head16_ta20.bin",
            remote_context="/home/booster/k1-stereo/ctx/stock_448x352_pc_sqnr_head16_ta20.bin",
            power_profile="balanced",
            target_fps=60,
            expected_run_s=12,
            est_npu_ms_profiler_cycles=9.92,
        ),
        K1RunStep(
            step_id="04a_head16_384x320_probe10",
            kind="probe_10",
            description="10-frame cool probe: Branch B LAS2-S 384x320 head16 (7.07 cm VIO; est. 8.11 ms / 123.3 fps raw HTP from profiler cycles)",
            local_context=f"{base}/las2s_perchan_sqnr_suite/build_stock_384x320_pc_sqnr_head16_ta20/ctx/stock_384x320_pc_sqnr_head16_ta20.bin",
            remote_context="/home/booster/k1-stereo/ctx/stock_384x320_pc_sqnr_head16_ta20.bin",
            expected_run_s=4,
            est_npu_ms_profiler_cycles=8.11,
        ),
        K1RunStep(
            step_id="04b_head16_384x320_concurrent",
            kind="replay_concurrent",
            description="668-frame concurrent replay: Branch B LAS2-S 384x320 head16 (7.07 cm VIO; est. 8.11 ms burst, power_saver @ 60 fps test)",
            local_context=f"{base}/las2s_perchan_sqnr_suite/build_stock_384x320_pc_sqnr_head16_ta20/ctx/stock_384x320_pc_sqnr_head16_ta20.bin",
            remote_context="/home/booster/k1-stereo/ctx/stock_384x320_pc_sqnr_head16_ta20.bin",
            power_profile="power_saver",
            target_fps=60,
            expected_run_s=12,
            est_npu_ms_profiler_cycles=8.11,
        ),
        K1RunStep(
            step_id="05a_zipstereo_s_v2_w8a8_probe10",
            kind="probe_10",
            description="10-frame cool probe: Branch B ZipStereo-S V2 ep31 W8A8 (12.42 cm VIO; est. 3.65 ms from same-family 3.35 ms anchor)",
            local_context=f"{base}/v2_ubuntu_eval/build_zip_stereo_s_v2_ep31_w8a8/ctx/zip_stereo_s_v2_ep31_w8a8.bin",
            remote_context="/home/booster/k1-stereo/ctx/zip_stereo_s_v2_ep31_w8a8.bin",
            expected_run_s=3,
            est_npu_ms_profiler_cycles=3.65,
        ),
        K1RunStep(
            step_id="05b_zipstereo_s_v2_w8a8_concurrent",
            kind="replay_concurrent",
            description="668-frame concurrent replay: Branch B ZipStereo-S V2 ep31 W8A8 (12.42 cm VIO; est. 3.65 ms burst / SVS 60 fps test)",
            local_context=f"{base}/v2_ubuntu_eval/build_zip_stereo_s_v2_ep31_w8a8/ctx/zip_stereo_s_v2_ep31_w8a8.bin",
            remote_context="/home/booster/k1-stereo/ctx/zip_stereo_s_v2_ep31_w8a8.bin",
            power_profile="power_saver",
            target_fps=60,
            expected_run_s=12,
            est_npu_ms_profiler_cycles=3.65,
        ),
    ]


def build_validated_plan_summary(config: SafeHarnessConfig, policy: SafeRunPolicy | None = None) -> dict[str, object]:
    """Assemble and validate the morning K1 safe-run plan without contacting the robot."""
    active_policy: SafeRunPolicy = policy if policy is not None else SafeRunPolicy()
    steps: list[K1RunStep] = default_morning_plan()
    rendered_steps: list[dict[str, object]] = []
    seen_transfers: set[str] = set()

    for step in steps:
        entry: dict[str, object] = {
            "step_id": step.step_id,
            "kind": step.kind,
            "description": step.description,
            "log_path": str(config.logs_dir / f"{step.step_id}.log"),
            "cooldown_after_s": active_policy.between_run_cooldown_s if step.kind != "pull_diag" else 0,
            "max_run_s": active_policy.max_run_duration_s,
            "est_npu_ms_profiler_cycles": step.est_npu_ms_profiler_cycles,
            "speed_estimate_basis": "estimate from profiler cycles" if step.est_npu_ms_profiler_cycles is not None else None,
        }
        if step.kind == "pull_diag":
            entry["command"] = [
                "rsync",
                "-az",
                f"--bwlimit={active_policy.rsync_bwlimit_kbps}",
                f"{config.k1_host}:~/k1diag/{{state,kmsg}}.log",
                str(config.logs_dir) + "/",
            ]
        else:
            assert step.local_context is not None and step.remote_context is not None
            if config.verify_local_contexts:
                verdict: GateVerdict = validate_transfer_size(Path(step.local_context), active_policy)
                if not verdict.ok:
                    raise ValueError(f"Step {step.step_id} failed transfer check: {verdict.reason}")
                entry["transfer_check"] = verdict.reason
            if step.local_context not in seen_transfers:
                entry["transfer_cmd"] = format_rsync_command(
                    step.local_context, config.k1_host, step.remote_context, active_policy
                )
                entry["post_transfer_pause_s"] = active_policy.post_transfer_pause_s
                seen_transfers.add(step.local_context)
            entry["runner_cmd"] = format_runner_command(step)
        rendered_steps.append(entry)

    return {
        "k1_host": config.k1_host,
        "safety_boundary": "INFERENCE ONLY — robot stays in damping; never touch motion/ROS/agent services; never pin cores 4-5",
        "policy": {
            "start_gpu_max_c": active_policy.start_gpu_max_c,
            "start_added_cpu_load_max": active_policy.start_added_cpu_load_max,
            "abort_cpu_max_c": active_policy.abort_cpu_max_c,
            "abort_gpu_max_c": active_policy.abort_gpu_max_c,
            "max_transfer_mb": active_policy.max_transfer_mb,
            "rsync_bwlimit_kbps": active_policy.rsync_bwlimit_kbps,
            "post_transfer_pause_s": active_policy.post_transfer_pause_s,
            "between_run_cooldown_s": active_policy.between_run_cooldown_s,
            "max_run_duration_s": active_policy.max_run_duration_s,
            "allow_chained_probe": active_policy.allow_chained_probe,
        },
        "steps": rendered_steps,
    }


def main(config: SafeHarnessConfig) -> dict[str, object]:
    """Validate and print (and optionally save) the morning K1 safe-run plan (dry-run only)."""
    summary: dict[str, object] = build_validated_plan_summary(config)
    payload: bytes = orjson.dumps(summary, option=orjson.OPT_INDENT_2) + b"\n"
    if config.plan_json_out is not None:
        config.plan_json_out.parent.mkdir(parents=True, exist_ok=True)
        config.plan_json_out.write_bytes(payload)
    print(payload.decode("utf-8"), end="")
    return summary
