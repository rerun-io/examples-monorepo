"""The schedules and samplers against numbers from the two reference tools (ComfyUI's own functions, run once on the CPU)."""

import pytest
import torch

from minimax_h3.sampler import Schedule, Step, advance, er_sde, er_sde_coefficients, res_multistep


def denoise(steps: list[Step], truth: tuple[float, float]) -> list[torch.Tensor]:
    """Video and sound from a model that predicts the truth in every step."""
    generator: torch.Generator = torch.Generator().manual_seed(0)
    states: list[torch.Tensor] = [torch.randn(64, generator=generator), torch.randn(16, generator=generator)]
    for step in steps:
        for stream, state in enumerate(states):
            predictions: list[torch.Tensor] = [torch.full_like(state, truth[stream])] * 3
            states[stream] = advance(step, stream, state, predictions, torch.randn(state.shape, generator=generator))
    return states


def test_the_outpainting_schedule_has_20_steps_from_pure_noise() -> None:
    schedule: Schedule = Schedule.linear(steps=20, video_shift=12.0, audio_shift=3.0)
    assert len(schedule.video) == len(schedule.audio) == 21
    assert schedule.video[[0, 1, 10, 19, 20]].tolist() == pytest.approx([1.0, 0.995633, 0.923077, 0.387097, 0.0], abs=1e-6)
    assert schedule.audio[[0, 1, 10, 19, 20]].tolist() == pytest.approx([1.0, 0.982759, 0.75, 0.136364, 0.0], abs=1e-6)


def test_the_removal_schedule_is_comfys_simple_one() -> None:
    schedule: Schedule = Schedule.comfy_simple(steps=12, video_shift=12.0, audio_shift=3.0)
    assert schedule.video[[1, 2, 5, 9, 11, 12]].tolist() == pytest.approx([0.992514, 0.983684, 0.943966, 0.8, 0.523908, 0.0], abs=1e-6)
    assert schedule.audio[[1, 2, 5, 9, 11, 12]].tolist() == pytest.approx([0.970713, 0.937781, 0.808118, 0.5, 0.215753, 0.0], abs=1e-6)


def test_res_multistep_leans_on_the_previous_prediction() -> None:
    steps: list[Step] = res_multistep(Schedule.linear(steps=20, video_shift=12.0, audio_shift=3.0))
    # the share of the previous prediction in the new one; the first and the last step are plain Euler steps
    for index, share in {1: -0.553447, 10: -0.603399, 18: -1.199592}.items():
        for stream in (0, 1):
            newest, previous = steps[index].predictions[stream]
            assert previous / (newest + previous) == pytest.approx(share, abs=1e-5)
    assert len(steps[0].predictions[0]) == len(steps[19].predictions[0]) == 1
    # sound keeps its own noise ratio
    assert steps[10].state == pytest.approx((0.907563 / 0.923077, 0.710526 / 0.75), abs=1e-5)


def test_er_sde_has_comfys_coefficients() -> None:
    schedule: Schedule = Schedule.comfy_simple(steps=12, video_shift=12.0, audio_shift=3.0)
    sigmas: torch.Tensor = schedule.video
    sigmas[0] = 0.999991655
    rows: list[tuple[float, ...]] = er_sde_coefficients(sigmas)
    golden: dict[int, tuple[float, ...]] = {
        0: (2.705e-13, 0.00748628, 0.0, 0.0, 0.992514),
        1: (0.466927, 0.0128206, -0.618945, 0.0, 0.867678),
        2: (0.700283, 0.0156011, -0.227616, 1.99554, 0.687134),
        10: (0.694198, 0.272261, -0.223084, 0.107838, 0.184445),
    }
    for index, expected in golden.items():
        assert rows[index] == pytest.approx(expected, rel=1e-3)
    assert er_sde(schedule)[0].times[0] == pytest.approx(0.0001 / 11.9989, rel=1e-6)  # shift(12, 0.9999), not 0


def test_er_sde_follows_a_straight_line_of_predictions() -> None:
    """The weights of the last three predictions are those of the divided differences: D, D' and D'' of a known curve."""
    schedule: Schedule = Schedule.comfy_simple(steps=12, video_shift=12.0, audio_shift=3.0)
    step: Step = er_sde(schedule)[5]
    sigmas: torch.Tensor = schedule.video
    ratio: torch.Tensor = sigmas / (1 - sigmas)
    _, newest, first, second, _ = er_sde_coefficients(sigmas.clamp(max=0.999991655))[5]
    curve = [3.0 * ratio[i] ** 2 + 2.0 * ratio[i] + 1.0 for i in (5, 4, 3)]
    slope = 3.0 * (ratio[5] + ratio[4]) + 2.0
    got = sum(weight * value for weight, value in zip(step.predictions[0], curve, strict=True))
    assert float(got) == pytest.approx(float(newest * curve[0] + first * slope + second * 6.0), rel=1e-9)


@pytest.mark.parametrize("steps", [res_multistep(Schedule.linear(20, 12.0)), er_sde(Schedule.comfy_simple(12, 12.0))], ids=["res", "er-sde"])
def test_a_model_that_knows_the_answer_gets_it(steps: list[Step]) -> None:
    video, audio = denoise(steps, truth=(0.7, -1.3))
    assert video.tolist() == pytest.approx([0.7] * 64, abs=1e-6)
    assert audio.tolist() == pytest.approx([-1.3] * 16, abs=1e-6)
    times: list[float] = [step.times[0] for step in steps]
    assert times == sorted(times)
