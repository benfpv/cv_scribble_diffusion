"""Tests for what steps back so that the user can draw."""

import pytest

from cv_scribble_diffusion.app import calm as calm_module
from cv_scribble_diffusion.app.calm import Calm, Fade


@pytest.fixture
def over_time(monkeypatch):
    """Call something for every frame while time passes, and return all the results."""
    class Clock:
        now = 100.0
        monotonic = staticmethod(lambda: Clock.now)

    monkeypatch.setattr(calm_module, "time", Clock)

    def pass_time(seconds, function, *args):
        results = []
        for _ in range(round(seconds * 50)):
            Clock.now += 0.02
            results.append(function(*args))
        return results

    return pass_time


@pytest.fixture
def after(over_time):
    """Let time pass for the controls, and return their strength at the end."""
    def pass_time(calm, seconds, drawing=False, on_canvas=True):
        return over_time(seconds, calm.strength, drawing, on_canvas)[-1]

    return pass_time


# -- fading ---------------------------------------------------------------------

def test_fade_goes_smoothly_there_and_back(over_time):
    fade = Fade()
    assert over_time(1, fade.towards, True) == [1.0] * 50
    away, back = over_time(0.4, fade.towards, False), over_time(0.4, fade.towards, True)
    assert away == sorted(away, reverse=True) and away[-1] == 0.0
    assert back == sorted(back) and back[-1] == 1.0
    for strengths in (away, back):
        assert len(set(strengths)) > 10
        assert max(abs(a - b) for a, b in zip(strengths, strengths[1:], strict=False)) < 0.15


def test_fade_that_is_turned_around_goes_on_from_there(over_time):
    fade = Fade()
    part = over_time(0.12, fade.towards, False)[-1]
    assert 0.3 < part < 0.7
    assert part < over_time(0.02, fade.towards, True)[0] < part + 0.15


# -- the controls -----------------------------------------------------------------

def test_controls_step_back_smoothly_while_one_draws(after):
    calm = Calm()
    assert after(calm, 1) == 1.0
    seen = [after(calm, 0.02, drawing=True) for _ in range(15)]
    assert seen == sorted(seen, reverse=True) and len(set(seen)) > 10
    assert after(calm, 5, drawing=True) == pytest.approx(0.22)


def test_controls_stay_away_between_two_strokes_and_come_back_after(after):
    calm = Calm()
    after(calm, 1, drawing=True)
    assert after(calm, 0.8) == pytest.approx(0.22)
    after(calm, 0.1, drawing=True)
    assert after(calm, 0.8) == pytest.approx(0.22)
    assert after(calm, 0.5) == 1.0


def test_controls_come_back_at_once_for_a_mouse_that_leaves_the_canvas(after):
    calm = Calm()
    after(calm, 1, drawing=True)
    assert after(calm, 0.3, on_canvas=False) == 1.0


def test_controls_that_were_shown_for_long_do_not_jump(after):
    calm = Calm()
    after(calm, 60)
    assert after(calm, 0.02, drawing=True) > 0.9


def test_controls_can_be_told_to_stay(after):
    calm = Calm(wanted=False)
    assert after(calm, 2, drawing=True) == 1.0
