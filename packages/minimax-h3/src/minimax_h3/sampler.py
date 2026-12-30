"""Noise schedules and samplers for H3, which denoises video and sound together, each with its own noise level.

A sampler is only a list of :class:`Step`: every step is a weighted sum of the state, the last predictions of the clean
latents, and fresh noise. All weights are known before the first step, so the loop has no solver state but the predictions.

Sound follows the video's weights. In the units ``sound * video_sigma / audio_sigma`` the sound is a latent on the video's
schedule whose clean value is ``video_shift / audio_shift`` times the real one (ComfyUI's form, which the reference tools use).
"""

from dataclasses import dataclass

import torch
from jaxtyping import Float, Float64
from torch import Tensor

FIRST_SIGMA_BASE: float = 0.9999
"""ER-SDE starts just below pure noise: at noise level 1 the log of the signal-to-noise ratio is infinite."""


def shifted(base: Float64[Tensor, "k"], shift: float) -> Float64[Tensor, "k"]:
    """H3's noise levels: ``shift`` moves an even grid from 1 to 0 towards much noise."""
    return shift * base / (1 + (shift - 1) * base)


@dataclass(frozen=True, slots=True)
class Schedule:
    """The noise level before every step, and 0 at the end."""

    base: Float64[Tensor, "k"]
    """The even grid behind both schedules, from 1 to 0."""
    video_shift: float
    """Shift of the video; H3's own is 12, its 768p LoRAs were trained with 6."""
    audio_shift: float = 3.0
    """Shift of the sound."""

    @classmethod
    def linear(cls, steps: int, video_shift: float, audio_shift: float = 3.0) -> "Schedule":
        """diffusers' grid, and ComfyUI's ``simple`` for step counts that divide 1000."""
        return cls(torch.linspace(1.0, 0.0, steps + 1, dtype=torch.float64), video_shift, audio_shift)

    @classmethod
    def comfy_simple(cls, steps: int, video_shift: float, audio_shift: float = 3.0) -> "Schedule":
        """ComfyUI's ``simple``: every ``1000 / steps``-th of 1000 entries, rounded down."""
        grid: list[float] = [1 - int(index * 1000 / steps) / 1000 for index in range(steps)]
        return cls(torch.tensor([*grid, 0.0], dtype=torch.float64), video_shift, audio_shift)

    @property
    def video(self) -> Float64[Tensor, "k"]:
        """Noise levels of the video."""
        return shifted(self.base, self.video_shift)

    @property
    def audio(self) -> Float64[Tensor, "k"]:
        """Noise levels of the sound."""
        return shifted(self.base, self.audio_shift)


@dataclass(frozen=True, slots=True)
class Step:
    """One call of the model and what follows from it."""

    sigmas: tuple[float, float]
    """Noise levels of video and sound at the call."""
    state: tuple[float, float]
    """Weight of the current state, for video and sound."""
    predictions: tuple[tuple[float, ...], tuple[float, ...]]
    """Weights of the predicted clean latents, the newest first, for video and sound."""
    noise: tuple[float, float]
    """Weight of fresh noise, for video and sound."""

    @property
    def times(self) -> tuple[float, float]:
        """What the model is told: 0 is pure noise, 1 is clean."""
        return 1 - self.sigmas[0], 1 - self.sigmas[1]


def _steps(schedule: Schedule, weights: list[tuple[float, tuple[float, ...], float]]) -> list[Step]:
    """Steps from the weights (state, predictions, noise) of the video; the sound's follow, as the module's text says."""
    video, audio = schedule.video.tolist(), schedule.audio.tolist()
    clean: float = schedule.video_shift / schedule.audio_shift
    steps: list[Step] = []
    for index, (state, predictions, noise) in enumerate(weights):
        before: float = video[index] / audio[index]
        last: bool = index == len(weights) - 1
        after: float = 1.0 if last else video[index + 1] / audio[index + 1]
        sound: tuple[float, ...] = predictions if last else tuple(clean * weight / after for weight in predictions)
        steps.append(Step((video[index], audio[index]), (state, state * before / after), (predictions, sound), (noise, noise / after)))
    return steps


def res_multistep(schedule: Schedule) -> list[Step]:
    """Second-order multistep sampler without fresh noise (ComfyUI's ``res_multistep``), for outpainting."""
    sigma: list[float] = schedule.video.tolist()
    weights: list[tuple[float, tuple[float, ...], float]] = []
    for index in range(len(sigma) - 1):
        ratio: float = sigma[index + 1] / sigma[index]
        if index == 0 or index == len(sigma) - 2:
            weights.append((ratio, (1 - ratio,), 0.0))
            continue
        h: Float64[Tensor, ""] = torch.log(torch.tensor(sigma[index] / sigma[index + 1], dtype=torch.float64))
        h_before: Float64[Tensor, ""] = torch.log(torch.tensor(sigma[index - 1] / sigma[index], dtype=torch.float64))
        phi1: Float64[Tensor, ""] = -torch.expm1(-h) / h
        lean: float = float(-(1 - phi1) / h_before / phi1)  # the share of the previous prediction; negative: away from it
        weights.append((ratio, ((1 - ratio) * (1 - lean), (1 - ratio) * lean), 0.0))
    return _steps(schedule, weights)


def euler(schedule: Schedule) -> list[Step]:
    """Plain first-order steps, for the distilled 4- and 8-step LoRAs."""
    sigma: list[float] = schedule.video.tolist()
    return _steps(schedule, [(after / before, (1 - after / before,), 0.0) for before, after in zip(sigma[:-1], sigma[1:], strict=True)])


def er_sde_coefficients(sigmas: Float64[Tensor, "k"]) -> list[tuple[float, float, float, float, float]]:
    """ER-SDE of third order: weights of state, prediction, its first and second divided difference, and noise.

    One row per step but the last, which takes the prediction as it is.
    """

    def phi(value: Float64[Tensor, "*n"]) -> Float64[Tensor, "*n"]:
        return value * (torch.exp(value**0.3) + 10)

    ratio: Float64[Tensor, "k"] = sigmas / (1 - sigmas)
    alpha: Float64[Tensor, "k"] = 1 - sigmas
    rows: list[tuple[float, float, float, float, float]] = []
    for index in range(len(sigmas) - 2):
        start, end = ratio[index], ratio[index + 1]
        shrink: Float64[Tensor, ""] = phi(end) / phi(start)
        width: Float64[Tensor, ""] = (start - end) / 200
        points: Float64[Tensor, "200"] = end + width * torch.arange(200, dtype=torch.float64)
        first: Float64[Tensor, ""] = (end - start) + (1 / phi(points)).sum() * width * phi(end)
        second: Float64[Tensor, ""] = (end - start) ** 2 / 2 + ((points - start) / phi(points)).sum() * width * phi(end)
        rows.append(
            (
                float(alpha[index + 1] / alpha[index] * shrink),
                float(alpha[index + 1] * (1 - shrink)),
                float(alpha[index + 1] * first) if index >= 1 else 0.0,
                float(alpha[index + 1] * second) if index >= 2 else 0.0,
                float(alpha[index + 1] * (end**2 - start**2 * shrink**2).clamp_min(0).sqrt()),
            )
        )
    return rows


def er_sde(schedule: Schedule) -> list[Step]:
    """Third-order sampler with fresh noise in every step (ComfyUI's ``er_sde``), for person removal."""
    base: Float64[Tensor, "k"] = schedule.base.clone()
    base[0] = FIRST_SIGMA_BASE
    # The sound's first level follows from the clipped video level, as in ComfyUI.
    schedule = Schedule(base, schedule.video_shift, schedule.audio_shift)
    ratio: Float64[Tensor, "k"] = schedule.video / (1 - schedule.video)
    weights: list[tuple[float, tuple[float, ...], float]] = []
    for index, (state, newest, first, second, noise) in enumerate(er_sde_coefficients(schedule.video)):
        # The divided differences, written out as weights of the last three predictions.
        predictions: list[float] = [newest, 0.0, 0.0]
        slope: float = 1 / float(ratio[index] - ratio[index - 1]) if index >= 1 else 0.0
        predictions[0] += first * slope
        predictions[1] -= first * slope
        if index >= 2:
            bend: float = 2 / float(ratio[index] - ratio[index - 2])
            slope_before: float = 1 / float(ratio[index - 1] - ratio[index - 2])
            predictions[0] += second * bend * slope
            predictions[1] -= second * bend * (slope + slope_before)
            predictions[2] += second * bend * slope_before
        weights.append((state, tuple(predictions[: min(index, 2) + 1]), noise))
    return _steps(schedule, [*weights, (0.0, (1.0,), 0.0)])


def advance(
    step: Step, stream: int, state: Float[Tensor, "*shape"], predictions: list[Float[Tensor, "*shape"]], noise: Float[Tensor, "*shape"] | None
) -> Float[Tensor, "*shape"]:
    """The state of one stream after a step.

    Args:
        step: The step that ends.
        stream: 0 for the video, 1 for the sound.
        state: Its state before the step.
        predictions: Its predicted clean latents, the newest first; older ones than the step needs are not read.
        noise: Fresh standard normal noise; None for steps without it.
    """
    after: Float[Tensor, "*shape"] = step.state[stream] * state
    for weight, prediction in zip(step.predictions[stream], predictions, strict=False):
        after = after + weight * prediction
    return after if noise is None or step.noise[stream] == 0.0 else after + step.noise[stream] * noise
