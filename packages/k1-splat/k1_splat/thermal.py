"""Offline mirror of the K1 GPU governor for budget analysis."""

from collections import deque
from math import ceil, floor, isfinite
from pathlib import Path

from k1_splat.budget import ThermalBand
from k1_splat.budget import ThermalGovernor as BurstGovernor
from k1_splat.config import ThermalBudgetSpec


def read_gpu_temp_c(root: Path = Path("/sys/class/thermal")) -> float | None:
    readings: list[float] = []
    for zone in root.glob("thermal_zone*"):
        try:
            kind: str = (zone / "type").read_text().lower()
            if "gpu" in kind and "cpu" not in kind:
                value: int = int((zone / "temp").read_text())
                if -40000 <= value <= 200000:
                    readings.append(value / 1000)
        except (OSError, ValueError):
            continue
    return max(readings, default=None)


class ThermalGovernor(BurstGovernor):
    """Combine the burst cooldown with a sliding window of completed GPU work."""

    gpu_idle_baseline_c: float = 82.0
    throttle_start_c: float = 86.0
    defer_hard_c: float = 89.0
    resume_c: float = 85.0
    min_duty: float = 0.05

    def __init__(self, spec: ThermalBudgetSpec | None = None) -> None:
        super().__init__(spec or ThermalBudgetSpec(max_duty_cycle=0.15))
        self._now: int = 0
        self._runs: deque[tuple[int, int]] = deque()
        self._limit: int = 0

    def update(self, temp_c: float | None) -> ThermalBand:
        base: int = floor(self.spec.max_duty_cycle * 1_000_000)
        if temp_c is None or not isfinite(temp_c) or temp_c >= self.defer_hard_c or (self.band == ThermalBand.DEFERRED and temp_c > self.resume_c):
            self.band = ThermalBand.DEFERRED
            self._limit = 0
        elif temp_c > self.throttle_start_c:
            self.band = ThermalBand.THROTTLED
            fraction: float = min(1.0, (temp_c - self.throttle_start_c) / (88.0 - self.throttle_start_c))
            self._limit = base - ceil(max(0, base - floor(self.min_duty * 1_000_000)) * fraction)
            if self._busy_ns:
                self._burst_ppm = min(self._burst_ppm, self._limit)
        else:
            self.band = ThermalBand.NORMAL
            self._limit = base
        return self.band

    @property
    def _cap_ppm(self) -> int:
        return self._limit

    @property
    def allowed_duty_at_temp(self) -> float:
        return self._limit / 1_000_000

    def _recent_ns(self, ahead: int) -> int:
        cutoff: int = self._now + ahead - self.spec.window_ms * 1_000_000
        return sum(max(0, end - max(start, cutoff)) for start, end in self._runs)

    @property
    def added_gpu_duty(self) -> float:
        return self._recent_ns(0) / (self.spec.window_ms * 1_000_000)

    def _advance(self, elapsed: int) -> None:
        self._now += elapsed
        while self._runs and self._runs[0][1] <= self._now - self.spec.window_ms * 1_000_000:
            self._runs.popleft()

    def record_step(self, elapsed_ms: float) -> None:
        super().record_step(elapsed_ms)
        elapsed: int = ceil(elapsed_ms * 1_000_000)
        self._runs.append((self._now, self._now + elapsed))
        self._advance(elapsed)

    def record_idle(self, elapsed_ms: float) -> None:
        super().record_idle(elapsed_ms)
        self._advance(floor(elapsed_ms * 1_000_000))

    def allowed_steps_in_burst(self, last_step_ms: float) -> int:
        upper: int = super().allowed_steps_in_burst(last_step_ms)
        lower: int = 0
        while lower < upper:
            mid: int = (upper + lower + 1) // 2
            ahead: int = mid * ceil(last_step_ms * 1_000_000)
            if self._recent_ns(ahead) + ahead <= self.spec.window_ms * self._limit:
                lower = mid
            else:
                upper = mid - 1
        return lower
