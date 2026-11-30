"""Static IMU metadata shared by ingestion and catalog consumers: the noise model and the applied time shift.

Each concept is its own archetype on the IMU entity (``/world/rig_NN/imu_MM``), logged ``static=True``. A field
left ``None`` is unknown and is not logged; zero is a known zero.
"""

from dataclasses import dataclass, fields
from math import isfinite

import pyarrow as pa
import rerun as rr
from serde import from_dict, serde


@serde
@dataclass(frozen=True, slots=True)
class ImuCalibration(rr.AsComponents):
    """Optional, isotropic continuous-time noise model; absent means unknown.

    Log on the IMU entity with ``static=True``. Estimated biases and timestamp
    corrections are not part of this sensor noise model (see :class:`ImuTimeShift`).
    """

    gyro_noise_density: float | None = None
    """Gyroscope white-noise density, rad/s/sqrt(Hz)."""
    accel_noise_density: float | None = None
    """Accelerometer white-noise density, m/s²/sqrt(Hz)."""
    gyro_bias_random_walk: float | None = None
    """Gyroscope bias random walk, rad/s²/sqrt(Hz)."""
    accel_bias_random_walk: float | None = None
    """Accelerometer bias random walk, m/s³/sqrt(Hz)."""
    rate_hz: float | None = None
    """Nominal sampling rate in Hz, not a measured stream rate."""
    source: str | None = None
    """Calibration source, including any assumption or placeholder status."""

    def __post_init__(self) -> None:
        for item in fields(self):
            value: float | str | None = getattr(self, item.name)
            if isinstance(value, float) and (not isfinite(value) or value < 0.0):
                raise ValueError(f"{item.name} must be finite and nonnegative")
        if self.rate_hz == 0.0:
            raise ValueError("rate_hz must be finite and positive")

    def as_component_batches(self) -> list[rr.DescribedComponentBatch]:
        batches: list[rr.DescribedComponentBatch] = []
        for item in fields(self):
            value: float | str | None = getattr(self, item.name)
            if value is None:
                continue
            batch: rr.ComponentBatchMixin = rr.components.TextBatch([value]) if isinstance(value, str) else rr.components.ScalarBatch([value])
            batches.append(batch.described(rr.ComponentDescriptor(
                f"simplecv.ImuCalibration:{item.name}", archetype="simplecv.ImuCalibration",
                component_type="rerun.components.Text" if isinstance(value, str) else "rerun.components.Scalar",
            )))
        return batches

    @classmethod
    def from_catalog(cls, table: pa.Table, entity: str) -> "ImuCalibration":
        """Read one IMU from a static catalog query, preserving absent fields.

        Args:
            table: One segment's ``filter_contents(...).reader(index=None)`` result.
            entity: Full path of the IMU entity.
        """
        values: dict[str, float | str] = {}
        for item in fields(cls):
            column: str = f"{entity}:simplecv.ImuCalibration:{item.name}"
            if column not in table.column_names:
                continue
            cells: list[list[float] | list[str]] = table[column].drop_null().to_pylist()
            if len(cells) != 1 or len(cells[0]) != 1:
                raise ValueError(f"{column}: expected one static calibration value")
            values[item.name] = cells[0][0]
        return from_dict(cls, values)


LEGACY_TIME_SHIFT_COLUMNS: dict[str, str] = {
    "applied_ns": "applied_time_shift_ns",
    "source": "time_shift_source",
    "spread_ns": "time_shift_spread_ns",
}
"""Untyped ``rr.AnyValues`` names layers written before ``ImuTimeShift`` carry, read when the typed column is absent.

Remove once every registered ``sensor_metadata``/base layer that carries them has been regenerated."""


@serde
@dataclass(frozen=True, slots=True)
class ImuTimeShift(rr.AsComponents):
    """The shift a conversion already added to this IMU's sample stamps; absent means unknown.

    A property of the conversion, not of the sensor: ``t_logged = t_raw + applied_ns``. Zero states that the
    stamps were left as the source wrote them. Log on the IMU entity with ``static=True``.
    """

    applied_ns: int | None = None
    """Signed shift added to every IMU stamp at conversion, nanoseconds."""
    source: str | None = None
    """Where the shift comes from (a calibration file, a measurement, or "none applied")."""
    spread_ns: int | None = None
    """Spread of the per-camera offsets the shift was averaged from, nanoseconds; absent when it was not averaged."""

    def __post_init__(self) -> None:
        if self.spread_ns is not None and self.spread_ns < 0:
            raise ValueError("spread_ns must be nonnegative")

    def as_component_batches(self) -> list[rr.DescribedComponentBatch]:
        batches: list[rr.DescribedComponentBatch] = []
        for item in fields(self):
            value: int | str | None = getattr(self, item.name)
            if value is None:
                continue
            component: str = f"simplecv.ImuTimeShift:{item.name}"
            if isinstance(value, str):
                batches.append(rr.components.TextBatch([value]).described(rr.ComponentDescriptor(
                    component, archetype="simplecv.ImuTimeShift", component_type="rerun.components.Text",
                )))
            else:  # Rerun has no integer scalar component; the column stays int64 so nanoseconds stay exact.
                batch: rr.AnyBatchValue = rr.AnyBatchValue(rr.ComponentDescriptor(component, archetype="simplecv.ImuTimeShift"), pa.array([value], pa.int64()))
                batches.append(rr.DescribedComponentBatch(batch, batch.descriptor))
        return batches

    @classmethod
    def from_catalog(cls, table: pa.Table, entity: str) -> "ImuTimeShift":
        """Read one IMU's shift from a static catalog query, falling back to the untyped columns of older layers.

        Args:
            table: One segment's ``filter_contents(...).reader(index=None)`` result.
            entity: Full path of the IMU entity.
        """
        values: dict[str, int | str] = {}
        for item in fields(cls):
            for column in (f"{entity}:simplecv.ImuTimeShift:{item.name}", f"{entity}:{LEGACY_TIME_SHIFT_COLUMNS[item.name]}"):
                cells: list[list[int] | list[str]] = table[column].drop_null().to_pylist() if column in table.column_names else []
                if not cells:  # absent, or null in this segment's rows of a query over several segments
                    continue
                if len(cells) != 1 or len(cells[0]) != 1:
                    raise ValueError(f"{column}: expected one static value")
                values[item.name] = cells[0][0]
                break
        return from_dict(cls, values)
