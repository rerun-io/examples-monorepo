"""Mirror the Rust burst scheduler and estimate K1 performance from proxy runs."""

from dataclasses import dataclass
from enum import StrEnum
from math import ceil, floor, isfinite
from pathlib import Path

from serde import serde

from k1_splat.config import ThermalBudgetSpec, load_runs


class ThermalBand(StrEnum):
    NORMAL = "normal"
    THROTTLED = "throttled"
    DEFERRED = "deferred"


class ThermalGovernor:
    """Account for one contiguous burst and its cooldown in integer nanoseconds."""

    def __init__(self, spec: ThermalBudgetSpec | None = None) -> None:
        self.spec: ThermalBudgetSpec = spec or ThermalBudgetSpec()
        self.band: ThermalBand | None = None
        self._busy_ns: int = 0
        self._idle_ns: int = 0
        self._burst_ppm: int = 0

    def update(self, temp_c: float | None) -> ThermalBand:
        """Latch a hot or missing reading until a sample below 87 C."""
        if temp_c is None or not isfinite(temp_c) or temp_c >= 89.5 or (self.band == ThermalBand.DEFERRED and temp_c >= 87.0):
            self.band = ThermalBand.DEFERRED
        elif temp_c >= 87.5:
            self.band = ThermalBand.THROTTLED
        else:
            self.band = ThermalBand.NORMAL
        if self._busy_ns and self.band == ThermalBand.THROTTLED:
            self._burst_ppm = min(self._burst_ppm, self._cap_ppm)
        return self.band

    @property
    def _cap_ppm(self) -> int:
        normal: int = floor(self.spec.max_duty_cycle * 1_000_000)
        if self.band == ThermalBand.THROTTLED:
            return min(normal // 2, 80_000)
        return normal if self.band == ThermalBand.NORMAL else 0

    def allowed_steps_in_burst(self, last_step_ms: float) -> int:
        """Return the remaining whole steps at the most recent measured latency."""
        if self._idle_ns or last_step_ms <= 0 or not isfinite(last_step_ms):
            return 0
        cap: int = min(self._burst_ppm, self._cap_ppm) if self._busy_ns else self._cap_ppm
        return max(0, self.spec.window_ms * cap - self._busy_ns) // ceil(last_step_ms * 1_000_000)

    def record_step(self, elapsed_ms: float) -> None:
        """Charge actual GPU time, rounding up to avoid undercounting."""
        if not isfinite(elapsed_ms) or elapsed_ms <= 0:
            raise ValueError("Expected positive finite GPU time")
        self._burst_ppm = min(self._burst_ppm, self._cap_ppm) if self._busy_ns else self._cap_ppm
        self._busy_ns += ceil(elapsed_ms * 1_000_000)

    def cooldown_ms(self) -> float:
        """Return remaining idle time, extending the period for a burst overrun."""
        if not self._busy_ns:
            return 0.0
        cap: int = max(1, self._burst_ppm)
        period_ns: int = max(self.spec.window_ms * 1_000_000, (self._busy_ns * 1_000_000 + cap - 1) // cap)
        return max(0, period_ns - self._busy_ns - self._idle_ns) / 1_000_000

    def record_idle(self, elapsed_ms: float) -> None:
        """Credit measured sleep and reset only after the full period."""
        if not isfinite(elapsed_ms) or elapsed_ms < 0:
            raise ValueError("Expected nonnegative finite idle time")
        self._idle_ns += floor(elapsed_ms * 1_000_000)
        if self.cooldown_ms() == 0.0:
            self._busy_ns = self._idle_ns = 0


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class GpuBudgetModel:
    """Proxy hardware characteristics for the measured workload."""

    gpu_tflops: float
    """FP32 throughput in TFLOPS."""
    mem_bw_gbps: float
    """Memory bandwidth in GB/s."""

    def __post_init__(self) -> None:
        if not all(isfinite(x) and x > 0 for x in (self.gpu_tflops, self.mem_bw_gbps)):
            raise ValueError("Expected finite positive throughput and bandwidth")


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class ScalingRow:
    """Adreno 740 projection based on one proxy measurement."""

    machine: str
    """Source host."""
    input: str
    """Source dataset."""
    gaussians: int
    """Target count."""
    step_ms: float
    """Estimated Adreno step latency."""
    steps_per_sec: tuple[float, float, float]
    """Continuous average rates at 10%, 15% and 20% duty."""


def scaling_table(path: Path, hosts: dict[str, GpuBudgetModel]) -> list[ScalingRow]:
    """Scale each run linearly in count, taking the larger compute or bandwidth slowdown."""
    rows: list[ScalingRow] = []
    for run in load_runs(path):
        if run.machine not in hosts or not run.gaussians:
            raise ValueError(f"{path}: need hardware and positive Gaussian count for {run.machine}")
        proxy: GpuBudgetModel = hosts[run.machine]
        slowdown: float = max(proxy.gpu_tflops / 3.4, proxy.mem_bw_gbps / 67.0)
        for count in (10_000, 25_000, 50_000):
            ms: float = run.train_ms_per_step * slowdown * count / run.gaussians
            rows.append(ScalingRow(run.machine, run.input, count, ms, (100 / ms, 150 / ms, 200 / ms)))
    return rows
