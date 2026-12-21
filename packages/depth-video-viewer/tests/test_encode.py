from pathlib import Path

import numpy as np
import pytest
from jaxtyping import UInt16

from depth_video_viewer.encode import (
    MAX_CODE,
    MAX_GOP,
    LeRobotCodes,
    LinearCodes,
    LogCodes,
    decode_av1,
    encode_av1,
    gray16le_to_codes,
    join_ivf,
    split_ivf,
    to_codes,
    to_log_codes,
)


def ramp(n: int, h: int, w: int) -> UInt16[np.ndarray, "n h w"]:
    f, y, x = np.meshgrid(np.arange(n), np.arange(h), np.arange(w), indexing="ij")
    return ((x * 37 + y * 101 + f * 53) % 1024).astype(np.uint16)


def test_lossless_round_trip_keeps_every_10_bit_code() -> None:
    """Truncating to eight bits destroys lossless 10-bit depth."""
    codes = ramp(12, 16, 32)
    samples = encode_av1(codes, gop=5)
    assert len(samples) == 12
    assert np.array_equal(decode_av1(samples, 16, 32), codes)


def test_ivf_split_inverts_join() -> None:
    """A zero-length IVF frame must not shift the next frame boundary."""
    samples = [b"\x12\x00", b"abc", b""]
    assert split_ivf(join_ivf(samples, 8, 8)) == samples


def test_ivf_split_reads_the_committed_libaom_fixture() -> None:
    """A wrong IVF header offset drops codes from the committed ramp."""
    ivf = (Path(__file__).parents[1] / "src/testdata/ramp_32x16_24f_gop10.ivf").read_bytes()
    samples = split_ivf(ivf)
    assert len(samples) == 24
    assert np.array_equal(decode_av1(samples, 16, 32), ramp(24, 16, 32))


@pytest.mark.parametrize("cut", [10, 33, -1, -16])
def test_truncated_or_foreign_ivf_is_rejected(cut: int) -> None:
    """Accepting a missing final frame, truncated header or VP9 would feed garbage to rav1d."""
    ivf = join_ivf([b"abc", b"defg"], 8, 8)
    with pytest.raises(ValueError, match="IVF"):
        split_ivf(ivf[:cut])
    with pytest.raises(ValueError, match="AV1 IVF"):
        split_ivf(ivf.replace(b"AV01", b"VP90"))


def test_codes_above_10_bits_are_rejected() -> None:
    """Values above 1023 would overflow the AV1 luma plane."""
    with pytest.raises(ValueError, match="10 bits"):
        encode_av1(np.full((1, 8, 8), 1024, np.uint16))


@pytest.mark.parametrize("gop", [0, MAX_GOP + 1])
def test_gops_the_viewer_cannot_seek_are_rejected(gop: int) -> None:
    """An oversized GOP makes some frames unreachable on seek."""
    with pytest.raises(ValueError, match="gop must be"):
        encode_av1(ramp(2, 8, 8), gop=gop)


def test_codes_are_linear_in_depth_with_zero_kept_as_no_depth() -> None:
    """Scaling must not move the no-depth sentinel or round half steps down."""
    depth = np.array([[[0, 1023, 2046]]], np.uint16)
    codes, unit = to_codes(depth)
    assert unit == 2.0
    assert codes.tolist() == [[[0, 512, 1023]]]


def test_positive_depths_that_would_become_no_depth_are_rejected() -> None:
    """A small positive depth must not silently disappear at coarse resolution."""
    # unit = 3000 / 1023 mm, so 1 mm rounds to code 0.
    with pytest.raises(ValueError, match="1 depths below"):
        to_codes(np.array([[[0, 1, 3000]]], np.uint16))


def test_log_codes_keep_zero_for_no_depth_and_clamp_to_the_range() -> None:
    """Clamping must not turn missing measurements into near surfaces."""
    log = LogCodes(depth_min=0.1, depth_max=10.0)
    codes = to_log_codes(np.array([[[0.0, 0.1, 10.0, 0.05, 25.0, np.nan]]]), log)
    assert codes.tolist() == [[[0, 1, 1023, 1, 1023, 0]]]
    assert log.to_metres(codes).tolist() == [[[0.0, 0.1, 10.0, 0.1, 10.0, 0.0]]]


def test_log_codes_follow_lerobots_normalisation_over_1022_steps() -> None:
    """Dividing by 1023 instead of 1022 shifts every legacy log step."""
    depth_m = np.linspace(0.3, 4.0, 5001)[None, None]
    expected = 1 + np.rint(1022 * (np.log(depth_m) - np.log(0.3)) / (np.log(4.0) - np.log(0.3)))
    assert np.array_equal(to_log_codes(depth_m, LogCodes(depth_min=0.3, depth_max=4.0)), expected)


def test_every_log_code_decodes_and_encodes_back_to_itself() -> None:
    """Floating-point drift must not move a decoded code into an adjacent bin."""
    log = LogCodes(depth_min=0.1, depth_max=10.0)
    codes = np.arange(MAX_CODE + 1, dtype=np.uint16)[None, None]
    depth_m = log.to_metres(codes)
    assert np.all(np.diff(depth_m[0, 0]) > 0)
    assert np.array_equal(to_log_codes(depth_m, log), codes)


@pytest.mark.parametrize(("depth_min", "depth_max"), [(0.0, 10.0), (1.0, 1.0), (0.1, np.inf)])
def test_log_ranges_that_cannot_quantise_are_rejected(depth_min: float, depth_max: float) -> None:
    """Invalid log ranges produce an undefined or infinite scale."""
    with pytest.raises(ValueError, match="log codes"):
        LogCodes(depth_min=depth_min, depth_max=depth_max)


def test_single_thread_capture_can_select_lossless_or_lossy() -> None:
    """Hard-coded lossless mode silently ignores a capture CRF."""
    codes: UInt16[np.ndarray, "n h w"] = ramp(6, 32, 64)
    exact: UInt16[np.ndarray, "n h w"] = decode_av1(encode_av1(codes, threads=1), 32, 64)
    lossy: UInt16[np.ndarray, "n h w"] = decode_av1(encode_av1(codes, threads=1, crf=42), 32, 64)
    np.testing.assert_array_equal(exact, codes)
    assert lossy.shape == codes.shape and np.any(lossy != codes)


@pytest.mark.parametrize(("version", "size"), [(1, 32), (0, 31), (0, 65535)])
def test_invalid_ivf_header(version: int, size: int) -> None:
    """An invalid header offset can skip all frames and return an empty stream."""
    ivf: bytes = join_ivf([b"a"], 8, 8)
    with pytest.raises(ValueError, match="IVF"):
        split_ivf(ivf[:4] + version.to_bytes(2, "little") + size.to_bytes(2, "little") + ivf[8:])


def test_linear_and_lerobot_codes_to_metres_and_gray16le_shift() -> None:
    """Linear, LeRobot, and MSB-aligned gray16le code decoders match their definitions."""
    linear = LinearCodes(meter=125.0)
    raw16: UInt16[np.ndarray, "2 2"] = np.array([[0, 125 << 6], [250 << 6, 1023 << 6]], dtype=np.uint16)
    codes: UInt16[np.ndarray, "2 2"] = gray16le_to_codes(raw16, bits=10)
    assert codes.tolist() == [[0, 125], [250, 1023]]
    np.testing.assert_allclose(linear.to_metres(codes), [[0.0, 1.0], [2.0, 1023.0 / 125.0]])

    lerobot = LeRobotCodes(depth_min=0.2, depth_max=6.0, shift=0.1, use_log=True)
    lr_codes: UInt16[np.ndarray, "2"] = np.array([0, 4095], dtype=np.uint16)
    np.testing.assert_allclose(lerobot.to_metres(lr_codes), [0.2, 6.0], rtol=1e-6)

    with pytest.raises(ValueError, match="bits"):
        gray16le_to_codes(raw16, bits=0)
    with pytest.raises(ValueError, match="12 bits"):
        lerobot.to_metres(np.array([4096], dtype=np.uint16))
