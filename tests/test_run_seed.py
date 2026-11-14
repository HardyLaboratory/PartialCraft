"""The run seed makes a run's trajectory draws reproducible without making them identical."""

import numpy as np
import pytest

# `src.design.binder_designer` imports PyRosetta at module scope. PyRosetta is
# licensed and not on PyPI, so this suite runs in the container and skips on a
# plain interpreter. Without this the import fails during collection, which
# aborts the whole run rather than skipping one file.
pytest.importorskip("pyrosetta")

from src.design.binder_designer import BinderDesigner


class _Advanced:
    def __init__(self, run_seed=None):
        self.run_seed = run_seed


class _Settings:
    def __init__(self, run_seed=None):
        self.advanced = _Advanced(run_seed)


def draws(run_seed=None, env=None, monkeypatch=None, n=6):
    """The (seed, length) pairs a run would draw, using the real seeding method."""
    if monkeypatch is not None:
        if env is None:
            monkeypatch.delenv("BINDCRAFT_RUN_SEED", raising=False)
        else:
            monkeypatch.setenv("BINDCRAFT_RUN_SEED", env)
    designer = BinderDesigner.__new__(BinderDesigner)
    designer.settings = _Settings(run_seed)
    designer._trajectory_rng = None
    designer._seed_run_rng()
    rng = designer._trajectory_rng if designer._trajectory_rng is not None else np.random
    return [(int(rng.randint(0, high=999999, size=1, dtype=int)[0]),
             int(rng.choice(np.arange(60, 101)))) for _ in range(n)]


def draws_with_interference(run_seed, monkeypatch, n=6, consume=7):
    """The same draws, with the rest of the engine using the global generator between
    trajectories. Two arms diverge in how much they consume, so this is the case that
    a shared generator cannot survive."""
    monkeypatch.delenv("BINDCRAFT_RUN_SEED", raising=False)
    designer = BinderDesigner.__new__(BinderDesigner)
    designer.settings = _Settings(run_seed)
    designer._trajectory_rng = None
    designer._seed_run_rng()
    rng = designer._trajectory_rng
    out = []
    for i in range(n):
        out.append((int(rng.randint(0, high=999999, size=1, dtype=int)[0]),
                    int(rng.choice(np.arange(60, 101)))))
        np.random.random(consume * (i + 1))
    return out


def test_same_seed_gives_the_same_trajectories(monkeypatch):
    assert (draws(run_seed=42, monkeypatch=monkeypatch)
            == draws(run_seed=42, monkeypatch=monkeypatch))


def test_different_seeds_give_different_trajectories(monkeypatch):
    assert (draws(run_seed=42, monkeypatch=monkeypatch)
            != draws(run_seed=43, monkeypatch=monkeypatch))


def test_trajectories_within_a_run_still_vary(monkeypatch):
    got = draws(run_seed=42, monkeypatch=monkeypatch)
    assert len({s for s, _ in got}) == len(got)


def test_unset_leaves_the_generator_alone(monkeypatch):
    """Two unseeded runs draw different trajectories, which is what a campaign wants."""
    assert draws(monkeypatch=monkeypatch) != draws(monkeypatch=monkeypatch)


def test_setting_beats_the_environment(monkeypatch):
    """The environment does not survive SLURM, Nextflow and apptainer; the setting does."""
    from_setting = draws(run_seed=42, env="43", monkeypatch=monkeypatch)
    assert from_setting == draws(run_seed=42, monkeypatch=monkeypatch)


def test_environment_is_used_when_the_setting_is_null(monkeypatch):
    assert draws(env="42", monkeypatch=monkeypatch) == draws(run_seed=42, monkeypatch=monkeypatch)


def test_a_seed_beyond_32_bits_is_accepted(monkeypatch):
    draws(run_seed=2**40 + 7, monkeypatch=monkeypatch)


def test_arms_stay_matched_when_the_engine_consumes_randomness(monkeypatch):
    """The defect this generator exists to fix.

    Two arms of an A/B draw from the global generator at different rates while a
    trajectory runs. A private generator is unaffected; a shared one is not, and only
    the first trajectory of the pair matches.
    """
    a = draws_with_interference(42, monkeypatch, consume=3)
    b = draws_with_interference(42, monkeypatch, consume=29)
    assert a == b


def test_a_shared_generator_would_only_match_the_first_draw(monkeypatch):
    """Guards the claim above: with the old approach the arms diverge after one draw."""
    def shared(consume):
        np.random.seed(42)
        out = []
        for i in range(6):
            out.append(int(np.random.randint(0, high=999999, size=1, dtype=int)[0]))
            np.random.random(consume * (i + 1))
        return out
    a, b = shared(3), shared(29)
    assert a[0] == b[0]
    assert a[1:] != b[1:]
