"""Which steps a run does: what needs what, what is reused, and what the page says before the start."""

from photo_spin.steps import Steps, plan_line, resolve

NOTHING: frozenset = frozenset()


def test_every_step_that_needs_no_other_works_alone() -> None:
    for alone in (Steps(True, False, False, False), Steps(False, True, False, False)):
        assert resolve(alone, NOTHING) == (alone, "")


def test_3d_without_a_video_turns_on_what_it_needs_and_says_so() -> None:
    steps, note = resolve(Steps(False, False, False, True), NOTHING)
    assert steps == Steps(False, True, True, True)
    assert "needs" in note and "video" in note


def test_a_finished_video_is_enough_for_the_later_steps() -> None:
    assert resolve(Steps(False, False, False, True), frozenset({"video", "masks"})) == (Steps(False, False, False, True), "")
    assert resolve(Steps(False, False, False, True), frozenset({"video"}))[0] == Steps(False, False, True, True)


def test_switching_the_video_off_switches_off_what_needs_it() -> None:
    steps, note = resolve(Steps(True, False, True, True), NOTHING, switched_off=True)
    assert steps == Steps(True, False, False, False)
    assert "video" in note


def test_the_plan_counts_only_the_steps_that_are_not_done() -> None:
    line: str = plan_line(Steps(True, True, True, True), frozenset({"cut_out", "video", "masks"}), video_model_loaded=True)
    assert "3D" in line.split("Ready")[0] and "video" not in line.split("Ready")[0]
    assert "load" in plan_line(Steps(), NOTHING, video_model_loaded=False)
    assert "at least one" in plan_line(Steps(False, False, False, False), NOTHING, video_model_loaded=False)
