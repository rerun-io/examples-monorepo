"""Static IMU metadata shared by ingestion and catalog consumers, one archetype per concept.

- :class:`ImuCalibration`: the sensor's noise model, on the IMU entity (``/world/rig_NN/imu_MM``).
- :class:`ImuTimeShift`: the shift a conversion already added to the IMU stamps, on the IMU entity.
- :class:`CameraImuTimeOffset`: the calibrated camera-to-IMU clock offset, on each camera entity.
- :class:`Gravity`: the gravity magnitude of the recording's world, once on ``/world``.

All are logged ``static=True``. A field left ``None`` is unknown and is not logged; zero is a known zero. Each
column is ``<entity>:simplecv.<Archetype>:<field>``. Layers written before the last three existed state the same
values as untyped ``rr.AnyValues`` columns; ``from_catalog`` reads those when the segment states none of the typed
record's fields, and never mixes the two generations in one record. Remove
that fallback once every registered layer that carries them has been regenerated.
"""

from dataclasses import dataclass, fields
from math import isfinite
from typing import ClassVar, Self

import pyarrow as pa
import rerun as rr
from serde import from_dict, serde

StaticValue = float | int | str
"""What one field holds: a float (Rerun ``Scalar``), an int (int64 column; Rerun has no integer scalar) or text."""


class StaticArchetype(rr.AsComponents):
    """One static record logged as a typed archetype and read back from a catalog query."""

    __slots__ = ()
    ARCHETYPE: ClassVar[str]
    """Archetype name; every column is ``<entity>:<ARCHETYPE>:<field>``."""
    LEGACY_COLUMNS: ClassVar[dict[str, str]] = {}
    """Field -> the untyped ``AnyValues`` name older layers carry it under, read when the typed column is absent."""

    def as_component_batches(self) -> list[rr.DescribedComponentBatch]:
        batches: list[rr.DescribedComponentBatch] = []
        for item in fields(self):  # pyrefly: ignore[bad-argument-type]
            value: StaticValue | None = getattr(self, item.name)
            if value is None:
                continue
            component: str = f"{self.ARCHETYPE}:{item.name}"
            if isinstance(value, str):
                batches.append(rr.components.TextBatch([value]).described(rr.ComponentDescriptor(
                    component, archetype=self.ARCHETYPE, component_type="rerun.components.Text",
                )))
            elif isinstance(value, float):
                batches.append(rr.components.ScalarBatch([value]).described(rr.ComponentDescriptor(
                    component, archetype=self.ARCHETYPE, component_type="rerun.components.Scalar",
                )))
            else:  # nanoseconds stay exact as int64; Rerun has no integer scalar component
                batch: rr.AnyBatchValue = rr.AnyBatchValue(rr.ComponentDescriptor(component, archetype=self.ARCHETYPE), pa.array([value], pa.int64()))
                batches.append(rr.DescribedComponentBatch(batch, batch.descriptor))
        return batches

    @classmethod
    def from_catalog(cls, table: pa.Table, entity: str) -> Self:
        """Read one entity's record from a static catalog query, preserving absent fields.

        Args:
            table: One segment's ``filter_contents(...).reader(index=None)`` result.
            entity: Full path of the entity the record is logged on.
        """
        typed: dict[str, str] = {item.name: f"{entity}:{cls.ARCHETYPE}:{item.name}" for item in fields(cls)}  # pyrefly: ignore[bad-argument-type]
        legacy: dict[str, str] = {name: f"{entity}:{column}" for name, column in cls.LEGACY_COLUMNS.items()}
        return cls._read(table, typed, legacy)

    @classmethod
    def _read(cls, table: pa.Table, typed: dict[str, str], legacy: dict[str, str]) -> Self:
        """The typed record when this segment states any of its fields, else the legacy one; never a mix of the two.

        A static layer with the typed record can sit over a base that still carries the untyped columns: taking each
        field from whichever generation has it would pair one generation's value with the other's provenance.
        """
        for columns in (typed, legacy):
            values: dict[str, StaticValue] = {}
            for name, column in columns.items():
                # A query over several segments has the column as soon as one of them states it; the others read null.
                cells: list[list[StaticValue]] = table[column].drop_null().to_pylist() if column in table.column_names else []
                if not cells:
                    continue
                if len(cells) != 1 or len(cells[0]) != 1:
                    raise ValueError(f"{column}: expected one static value")
                values[name] = cells[0][0]
            if values:
                return from_dict(cls, values)
        return cls()


@serde
@dataclass(frozen=True, slots=True)
class ImuCalibration(StaticArchetype):
    """Optional, isotropic continuous-time noise model; absent means unknown.

    Log on the IMU entity with ``static=True``. Estimated biases and timestamp
    corrections are not part of this sensor noise model (see :class:`ImuTimeShift`).
    """

    ARCHETYPE: ClassVar[str] = "simplecv.ImuCalibration"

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


@serde
@dataclass(frozen=True, slots=True)
class ImuTimeShift(StaticArchetype):
    """The shift a conversion already added to this IMU's sample stamps; absent means unknown.

    A property of the conversion, not of the sensor: ``t_logged = t_raw + applied_ns``. Zero states that the
    stamps were left as the source wrote them. Log on the IMU entity with ``static=True``.
    """

    ARCHETYPE: ClassVar[str] = "simplecv.ImuTimeShift"
    LEGACY_COLUMNS: ClassVar[dict[str, str]] = {"applied_ns": "applied_time_shift_ns", "source": "time_shift_source", "spread_ns": "time_shift_spread_ns"}

    applied_ns: int | None = None
    """Signed shift added to every IMU stamp at conversion, nanoseconds."""
    source: str | None = None
    """Where the shift comes from (a calibration file, a measurement, or "none applied")."""
    spread_ns: int | None = None
    """Spread of the per-camera offsets the shift was averaged from, nanoseconds; absent when it was not averaged."""

    def __post_init__(self) -> None:
        if self.spread_ns is not None and self.spread_ns < 0:
            raise ValueError("spread_ns must be nonnegative")


@serde
@dataclass(frozen=True, slots=True)
class CameraImuTimeOffset(StaticArchetype):
    """A camera's calibrated clock offset to an IMU, as the source states it: ``t_imu = t_camera + offset_ns``.

    A property of the source (Kalibr's ``timeshift_cam_imu``), not of the conversion: it says nothing about what was
    applied (see :class:`ImuTimeShift`) and must not be applied a second time. Log on the camera entity.
    """

    ARCHETYPE: ClassVar[str] = "simplecv.CameraImuTimeOffset"
    LEGACY_COLUMNS: ClassVar[dict[str, str]] = {"offset_ns": "camera_imu_time_offset_ns", "reference": "time_offset_reference", "source": "time_offset_source"}

    offset_ns: int | None = None
    """Calibrated offset, nanoseconds (Kalibr's seconds rounded)."""
    reference: str | None = None
    """Full path of the IMU entity the offset is to."""
    source: str | None = None
    """The calibration entry it comes from."""


@serde
@dataclass(frozen=True, slots=True)
class Gravity(StaticArchetype):
    """The gravity magnitude of the recording's world, stated once on ``/world``; absent means unknown.

    Consumers that integrate an IMU use it in place of a default (slam-rs: 9.81 m/s²). A synthetic dataset states the
    value its IMU was generated with.
    """

    ARCHETYPE: ClassVar[str] = "simplecv.Gravity"

    magnitude_ms2: float | None = None
    """Gravity magnitude, m/s²."""
    source: str | None = None
    """Where the value comes from."""

    def __post_init__(self) -> None:
        if self.magnitude_ms2 is not None and (not isfinite(self.magnitude_ms2) or self.magnitude_ms2 <= 0.0):
            raise ValueError("magnitude_ms2 must be finite and positive")

    @classmethod
    def from_catalog(cls, table: pa.Table, entity: str, *, imu_entity: str | None = None) -> Self:
        """Read the world's gravity; with ``imu_entity``, fall back to the untyped ``gravity_ms2`` older layers put there.

        Args:
            table: One segment's static query, holding ``entity`` (and ``imu_entity``).
            entity: The world entity, ``/world``.
            imu_entity: The IMU whose ``gravity_ms2`` column layers written before this archetype carry.
        """
        typed: dict[str, str] = {"magnitude_ms2": f"{entity}:{cls.ARCHETYPE}:magnitude_ms2", "source": f"{entity}:{cls.ARCHETYPE}:source"}
        return cls._read(table, typed, {} if imu_entity is None else {"magnitude_ms2": f"{imu_entity}:gravity_ms2"})
