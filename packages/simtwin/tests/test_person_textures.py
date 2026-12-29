from simtwin.person_textures import training_ids


def test_episode_split_replaces_main_holdouts():
    assert training_ids([6, 10, 20], held_out_frames=(6, 20)) == [10]


def test_rejects_holdout_photometry():
    from types import SimpleNamespace

    import pytest

    from simtwin.person_textures import solve

    with pytest.raises(ValueError, match="invalid training frames"):
        solve("glasses", {}, None, [10], SimpleNamespace(training_ids=[6]), None, 8, held_out_frames=(6, 20))
