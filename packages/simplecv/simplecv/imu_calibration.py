"""Static IMU metadata shared by ingestion and catalog consumers, one archetype per concept.

- :class:`ImuCalibration`: the sensor's noise model, on the IMU entity (``/world/rig_NN/imu_MM``).
- :class:`ImuTimeShift`: the shift a conversion already added to the IMU stamps, on the IMU entity.
- :class:`CameraImuTimeOffset`: the calibrated camera-to-IMU clock offset, on each camera entity.
- :class:`Gravity`: the gravity magnitude of the recording's world, once on ``/world``.

All are logged ``static=True``. A field left ``None`` is unknown and is not logged; zero is a known zero. Each
column is ``<entity>:simplecv.<Archetype>:<field>``. Readers accept only these typed records. Layers written before
the last three existed state the same values as untyped ``rr.AnyValues`` columns; ``from_catalog`` refuses such a
segment with an error that names the columns and the fix (rewrite its ``sensor_metadata`` layer), unless the typed
record is also there (a rewritten layer over a base that keeps the old columns), in which case the typed one is read.
"""

from dataclasses import dataclass, fields
from math import isfinite
from typing import ClassVar, Self, get_args, get_type_hints

import pyarrow as pa
import rerun as rr
from serde import from_dict, serde

StaticValue = float | int | str
"""What one field holds: a float (Rerun ``Scalar``), an int (int64 nanoseconds) or text."""
NANOSECONDS: str = "simplecv.components.Nanoseconds"
"""Component type of the int64 nanosecond fields; Rerun has no integer scalar component."""
ARROW_TYPES: dict[type, tuple[pa.DataType, ...]] = {float: (pa.float64(),), int: (pa.int64(),), str: (pa.string(), pa.large_string())}
"""Value types a field of each Python type may be stored as; anything else is malformed, never coerced."""


def field_type(annotation: object) -> type:
    """The Python type of an optional field annotation (``float | None`` -> ``float``)."""
    candidates: list[type] = [arg for arg in get_args(annotation) or (annotation,) if isinstance(arg, type) and arg is not type(None)]
    return candidates[0]


class StaticArchetype(rr.AsComponents):
    """One static record logged as a typed archetype and read back from a catalog query."""

    __slots__ = ()
    ARCHETYPE: ClassVar[str]
    """Archetype name; every column is ``<entity>:<ARCHETYPE>:<field>``."""
    PRIMARY: ClassVar[str | None] = None
    """The field whose presence means the typed record is there; a record without it is checked for untyped columns."""
    UNTYPED_COLUMNS: ClassVar[tuple[str, ...]] = ()
    """The untyped ``AnyValues`` names unmigrated layers carry on the entity instead; never read, only detected."""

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
            else:  # nanoseconds stay exact as int64
                descriptor: rr.ComponentDescriptor = rr.ComponentDescriptor(component, archetype=self.ARCHETYPE, component_type=NANOSECONDS)
                batch: rr.AnyBatchValue = rr.AnyBatchValue(descriptor, pa.array([value], pa.int64()))
                batches.append(rr.DescribedComponentBatch(batch, batch.descriptor))
        return batches

    @classmethod
    def untyped_columns(cls, table: pa.Table, entity: str) -> list[str]:
        """The untyped columns of an unmigrated layer that ``table`` holds a value in, for the record on ``entity``."""
        candidates: list[str] = [f"{entity}:{column}" for column in cls.UNTYPED_COLUMNS]
        return [column for column in candidates if column in table.column_names and table[column].drop_null().length() > 0]

    @classmethod
    def from_catalog(cls, table: pa.Table, entity: str) -> Self:
        """Read the typed record on ``entity`` from a static catalog query; absent fields stay unknown.

        Args:
            table: One segment's ``filter_contents(...).reader(index=None)`` result.
            entity: Full path of the entity the record is logged on.

        Raises:
            ValueError: A field's column is malformed (not one valid value of the field's type), or the record's
                ``PRIMARY`` field is absent while the segment carries an untyped column of an unmigrated layer.
        """
        hints: dict[str, object] = get_type_hints(cls)
        values: dict[str, StaticValue] = {}
        for item in fields(cls):  # pyrefly: ignore[bad-argument-type]
            column: str = f"{entity}:{cls.ARCHETYPE}:{item.name}"
            if column not in table.column_names:
                continue
            # A query over several segments has the column as soon as one of them states it; the others read null.
            cells: pa.ChunkedArray = table[column].drop_null()
            if len(cells) == 0:
                continue
            stored: pa.DataType = table.schema.field(column).type
            expected: tuple[pa.DataType, ...] = ARROW_TYPES[field_type(hints[item.name])]
            if not (pa.types.is_list(stored) or pa.types.is_large_list(stored)) or stored.value_type not in expected:
                raise ValueError(f"{column}: stored as {stored}, expected a list of {' or '.join(map(str, expected))}")
            cell: list[StaticValue | None] = cells.to_pylist()[0]
            if len(cells) != 1 or len(cell) != 1 or cell[0] is None:
                raise ValueError(f"{column}: expected one valid static value, got {cells.to_pylist()}")
            values[item.name] = cell[0]
        if (cls.PRIMARY is None or cls.PRIMARY not in values) and (stated := cls.untyped_columns(table, entity)):
            raise ValueError(
                f"{entity} has no {cls.ARCHETYPE} record but states {', '.join(stated)} as untyped columns from before it; "
                "rewrite this segment's sensor_metadata layer (or reconvert it) to carry the typed record"
            )
        return from_dict(cls, values)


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
    PRIMARY: ClassVar[str | None] = "applied_ns"
    UNTYPED_COLUMNS: ClassVar[tuple[str, ...]] = ("applied_time_shift_ns", "time_shift_source", "time_shift_spread_ns")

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
    PRIMARY: ClassVar[str | None] = "offset_ns"
    UNTYPED_COLUMNS: ClassVar[tuple[str, ...]] = ("camera_imu_time_offset_ns", "time_offset_reference", "time_offset_source")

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
    PRIMARY: ClassVar[str | None] = "magnitude_ms2"

    magnitude_ms2: float | None = None
    """Gravity magnitude, m/s²."""
    source: str | None = None
    """Where the value comes from."""

    def __post_init__(self) -> None:
        if self.magnitude_ms2 is not None and (not isfinite(self.magnitude_ms2) or self.magnitude_ms2 <= 0.0):
            raise ValueError("magnitude_ms2 must be finite and positive")

    @classmethod
    def untyped_columns(cls, table: pa.Table, entity: str) -> list[str]:
        """Unmigrated layers put an untyped ``gravity_ms2`` on an IMU, not on the world: look on every entity."""
        return [column for column in table.column_names if column.endswith(":gravity_ms2") and table[column].drop_null().length() > 0]
