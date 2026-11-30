from pathlib import Path

import numpy as np
import pytest

from depth_video_viewer.encode import MAX_CODE, MAX_GOP, LogCodes, Nvenc, decode_av1, encode_av1, join_ivf, split_ivf, to_codes, to_log_codes


def ramp(n: int, h: int, w: int) -> np.ndarray:
    f, y, x = np.meshgrid(np.arange(n), np.arange(h), np.arange(w), indexing="ij")
    return ((x * 37 + y * 101 + f * 53) % 1024).astype(np.uint16)


def test_lossless_round_trip_keeps_every_10_bit_code() -> None:
    codes = ramp(12, 16, 32)
    samples = encode_av1(codes, gop=5)
    assert len(samples) == 12
    assert np.array_equal(decode_av1(samples, 16, 32), codes)


def test_ivf_split_inverts_join() -> None:
    samples = [b"\x12\x00", b"abc", b""]
    assert split_ivf(join_ivf(samples, 8, 8)) == samples


def test_ivf_split_reads_the_committed_libaom_fixture() -> None:
    ivf = (Path(__file__).parents[1] / "src/testdata/ramp_32x16_24f_gop10.ivf").read_bytes()
    samples = split_ivf(ivf)
    assert len(samples) == 24
    assert np.array_equal(decode_av1(samples, 16, 32), ramp(24, 16, 32))


@pytest.mark.parametrize("cut", [10, 33, -1])
def test_truncated_or_foreign_ivf_is_rejected(cut: int) -> None:
    ivf = join_ivf([b"abc", b"defg"], 8, 8)
    with pytest.raises(ValueError, match="IVF"):
        split_ivf(ivf[:cut])
    with pytest.raises(ValueError, match="AV1 IVF"):
        split_ivf(ivf.replace(b"AV01", b"VP90"))


def test_codes_above_10_bits_are_rejected() -> None:
    with pytest.raises(ValueError, match="10 bits"):
        encode_av1(np.full((1, 8, 8), 1024, np.uint16))


@pytest.mark.parametrize("gop", [0, MAX_GOP + 1])
def test_gops_the_viewer_cannot_seek_are_rejected(gop: int) -> None:
    with pytest.raises(ValueError, match="gop must be"):
        encode_av1(ramp(2, 8, 8), gop=gop)


def test_codes_are_linear_in_depth_with_zero_kept_as_no_depth() -> None:
    depth = np.array([[[0, 1023, 2046]]], np.uint16)
    codes, unit = to_codes(depth)
    assert unit == 2.0
    assert codes.tolist() == [[[0, 512, 1023]]]


def test_positive_depths_that_would_become_no_depth_are_rejected() -> None:
    # unit = 3000 / 1023 mm, so 1 mm rounds to code 0.
    with pytest.raises(ValueError, match="1 depths below"):
        to_codes(np.array([[[0, 1, 3000]]], np.uint16))


def test_log_codes_keep_zero_for_no_depth_and_pin_the_range_ends() -> None:
    log = LogCodes(depth_min=0.1, depth_max=10.0, shift=0.0)
    depth_m = np.array([[[0.0, 0.1, 10.0, 0.05, 25.0, np.nan]]])
    codes = to_log_codes(depth_m, log)
    # Below depth_min and above depth_max clamp to the range ends, as LeRobot clips; zero and NaN are no depth.
    assert codes.tolist() == [[[0, 1, 1023, 1, 1023, 0]]]
    assert log.to_metres(codes).tolist() == [[[0.0, 0.1, 10.0, 0.1, 10.0, 0.0]]]


def test_log_codes_follow_lerobots_normalisation_over_1022_steps() -> None:
    log = LogCodes(depth_min=0.01, depth_max=10.0, shift=3.5)
    depth_m = np.linspace(0.01, 10.0, 5001)[None, None]
    a, b = np.log(0.01 + 3.5), np.log(10.0 + 3.5)
    expected = 1 + np.rint(1022 * (np.log(depth_m + 3.5) - a) / (b - a))
    assert np.array_equal(to_log_codes(depth_m, log), expected)


def test_every_log_code_decodes_and_encodes_back_to_itself() -> None:
    for log in (LogCodes(), LogCodes(depth_min=0.01, depth_max=10.0, shift=3.5)):
        codes = np.arange(MAX_CODE + 1, dtype=np.uint16)[None, None]
        depth_m = log.to_metres(codes)
        assert np.all(np.diff(depth_m[0, 0]) > 0)
        assert np.array_equal(to_log_codes(depth_m, log), codes)


def test_log_step_grows_with_depth() -> None:
    # Pure log 0.1-10 m: the step is depth x ln(100) / 1022, 4.5 mm at 1 m.
    depth_m = LogCodes(depth_min=0.1, depth_max=10.0, shift=0.0).to_metres(np.arange(1, MAX_CODE + 1, dtype=np.uint16)[None, None])[0, 0]
    at_1m = int(np.searchsorted(depth_m, 1.0))
    assert 1e3 * (depth_m[at_1m] - depth_m[at_1m - 1]) == pytest.approx(4.5, abs=0.02)


@pytest.mark.parametrize(("depth_min", "depth_max", "shift"), [(0.0, 10.0, 0.0), (1.0, 1.0, 0.0), (0.1, np.inf, 0.0), (0.1, 10.0, -0.2)])
def test_log_parameters_that_cannot_quantise_are_rejected(depth_min: float, depth_max: float, shift: float) -> None:
    with pytest.raises(ValueError, match="log codes"):
        LogCodes(depth_min=depth_min, depth_max=depth_max, shift=shift)


def test_a_guard_moves_depth_above_the_codes_that_mean_no_depth() -> None:
    log = LogCodes(depth_min=0.1, depth_max=10.0, shift=0.0, guard=24)
    codes = to_log_codes(np.array([[[0.0, 0.1, 1.0, 10.0]]]), log)
    assert codes[0, 0, [0, 1, 3]].tolist() == [0, 25, 1023]
    table = log.metres_per_code()
    assert np.all(table[:25] == 0.0) and table[25] == 0.1 and table[1023] == 10.0
    assert np.all(np.diff(table[25:]) > 0)
    every = np.arange(25, MAX_CODE + 1, dtype=np.uint16)[None, None]
    assert np.array_equal(to_log_codes(log.to_metres(every), log), every)


def test_linear_depths_that_would_land_in_the_guard_are_rejected() -> None:
    # unit 1 mm: 5 mm rounds to code 5, inside a guard of 8.
    with pytest.raises(ValueError, match="codes 0-8"):
        to_codes(np.array([[[0, 5, 1000]]], np.uint16), guard=8)


@pytest.mark.parametrize("shift", [1e15, 1e20])
def test_a_shift_that_collapses_the_log_range_is_rejected(shift: float) -> None:
    # depth_min + shift == depth_max + shift (or nearly) in float64: codes would decode to one depth or to garbage.
    with pytest.raises(ValueError, match="increasing depths"):
        LogCodes(depth_min=0.1, depth_max=20.0, shift=shift)


def test_nvenc_rejects_odd_frame_sizes() -> None:
    with pytest.raises(ValueError, match="even"):
        Nvenc().frames(np.zeros((1, 121, 160), np.uint16))
