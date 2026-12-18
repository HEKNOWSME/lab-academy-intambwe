import inspect
import json
from pathlib import Path

import numpy as np
import pytest

from intambwe import (ACTIVITIES, FEATURES, POWER, Tag, accumulator_bits, battery_days, budget, calibration,
                      canary_decision, check_window, check_window_plain, classify, classify_int, classify_plain,
                      features, features_plain, in_stage, integer_model, labelled_windows, load_model, load_motion,
                      main, message, model_id, personal_or_global, personalise, receive, release, rotate, simulate,
                      summarise, to_codes, total_minutes, train, windows)

HERE = Path(__file__).parent
rng = np.random.default_rng(0)


def resting(n=128, noise=0.005):
    """A sensor lying still on its back: gravity on z, a little noise."""
    return np.array([0.0, 0.0, 1.0]) + rng.normal(0, noise, (n, 3))


def walking(n=128, steps_per_second=2.0):
    t = np.arange(n) / 50
    w = resting(n)
    w[:, 0] += 1.0 + 0.3 * np.sin(2 * np.pi * steps_per_second * t)      # upright: gravity on x, bouncing
    w[:, 2] -= 1.0                                                     # no gravity on z
    return w


def test_windows_overlap_by_half_and_drop_the_incomplete_end():
    stream = np.arange(300 * 3, dtype=float).reshape(300, 3)
    w = windows(stream)
    assert w.shape == (3, 128, 3)                         # starts 0, 64, 128 (192 would need 320 readings)
    assert (w[1][:64] == w[0][64:]).all()


def test_features_have_the_documented_names_and_gravity_direction():
    f = features(resting()[None])[0]
    assert len(f) == len(FEATURES) == 18
    assert f[:3] == pytest.approx([0, 0, 1], abs=0.02)   # lying still: gravity along z


def test_walking_has_a_rhythm_at_its_step_period():
    f = dict(zip(FEATURES, features(walking()[None])[0]))
    assert f["rhythm 0.50 s"] > 0.8                       # 2 steps a second: the size repeats every 25 readings
    assert f["rhythm 0.16 s"] < f["rhythm 0.50 s"]


def test_plain_python_features_match_numpy():
    for w in (resting(), walking()):
        assert features_plain(w.tolist()) == pytest.approx(features(w[None])[0].tolist(), abs=1e-9)


def test_training_separates_two_clear_activities_and_the_device_agrees():
    x = np.array([features(walking(steps_per_second=s)[None])[0] for s in rng.uniform(1.6, 2.4, 40)]
                 + [features(resting()[None])[0] for _ in range(40)])
    y = np.array([0] * 40 + [5] * 40)
    model = train(x, y, steps=300)
    assert (classify(model, x) == y).all()
    assert [classify_plain(model, row.tolist()) for row in x] == classify(model, x).tolist()


def test_calibration_turns_a_tilted_tag_back_to_upright():
    sideways = np.array([[0, 0, 1.0], [0, 1, 0], [-1, 0, 0]])           # clipped on turned 90 degrees
    standing = rotate(np.array([1.0, 0.02, -0.01]) + rng.normal(0, 0.01, (250, 3)), sideways)
    fixed = rotate(standing, calibration(standing))
    assert fixed.mean(0) / np.linalg.norm(fixed.mean(0)) == pytest.approx([1, 0, 0], abs=1e-9)
    assert np.allclose(calibration(np.tile([0.5, 0.0, 0.0], (10, 1))), np.eye(3))
    upside_down = calibration(np.tile([-1.0, 0.0, 0.0], (10, 1)))
    assert rotate([[-1.0, 0.0, 0.0]], upside_down)[0] == pytest.approx([1, 0, 0])


def test_guard_refuses_what_a_working_sensor_cannot_send():
    assert check_window(resting()) is None
    assert check_window(walking()) is None
    assert check_window(np.tile([0.1, -0.2, 0.98], (128, 1))).startswith("stuck")
    assert check_window(np.clip(walking() * 4, -2, 2)).startswith("saturated")
    assert check_window(resting() * 0.1).startswith("no gravity")


def test_summary_counts_minutes_and_refusals_and_the_message_is_small():
    model = {"version": 7, "weights": [[0.0] * 6 for _ in FEATURES], "bias": [0, 0, 0, 0, 0, 1.0]}   # always lying
    stream = np.vstack([resting(64 * 20), np.tile([0.1, -0.2, 0.98], (64 * 10, 1))])
    s = summarise(model, stream)
    assert s["model"] == 7 and set(s["minutes"]) == {"lying"}
    assert s["refused"]["stuck"] > 0
    topic, payload = message("tag-01", s)
    assert topic == "intambwe/tag-01/hourly" and len(payload.encode()) < 120


def test_a_repeated_message_is_counted_once():
    store = {}
    for hour, walking in ((0, 2.0), (1, 3.5), (1, 3.5), (0, 2.0)):          # QoS 1 resent two messages
        receive(store, *message("tag-01", {"hour": hour, "model": 1, "minutes": {"walking": walking}, "refused": {}}))
    receive(store, *message("tag-02", {"hour": 0, "model": 1, "minutes": {"walking": 9.0}, "refused": {}}))
    assert total_minutes(store, "tag-01") == {"walking": 5.5}
    assert len(store) == 3


def test_the_real_model_keeps_its_measured_quality():
    readings, recordings = load_motion(HERE / "motion.json")
    assert len({r["person"] for r in recordings}) == 30
    x, y, people = labelled_windows(readings, recordings, "train")
    model = train(features(x), y)
    tx, ty, tp = labelled_windows(readings, recordings, "test")
    assert not set(people) & set(tp)                       # the test people were never trained on
    assert (classify(model, features(tx)) == ty).mean() >= 0.85
    assert all(check_window(w) is None for w in tx)        # the guard refuses no real window


def test_command_line(tmp_path, capsys):
    model = tmp_path / "model.json"
    assert main(["train", str(HERE / "motion.json"), str(model)]) == 0
    assert json.loads(model.read_text())["activities"] == ACTIVITIES
    assert main(["summary", str(HERE / "motion.json"), str(model), "9"]) == 0
    assert capsys.readouterr().out.splitlines()[-1].startswith("intambwe/tag-09/hourly {")
    assert main(["summary", str(HERE / "motion.json"), str(model), "99"]) == 2
    assert main(["evaluate", str(HERE / "motion.json"), str(model), "--gate", "0.85"]) == 0
    assert main(["evaluate", str(HERE / "motion.json"), str(model), "--gate", "0.99"]) == 1     # below the gate
    capsys.readouterr()
    assert main(["simulate", str(HERE / "motion.json"), str(model), "9", "--report-seconds", "60", "--loss", "0.2"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[0].startswith("intambwe/tag-09/hourly {") and json.loads(out[-1])["lost"] == 0
    edited = json.loads(model.read_text())
    edited["bias"][0] += 1
    model.write_text(json.dumps(edited))
    assert main(["evaluate", str(HERE / "motion.json"), str(model)]) == 1                       # refused, not run


def test_the_integer_model_fits_its_types_and_agrees_with_the_float_model():
    readings, recordings = load_motion(HERE / "motion.json")
    x, y, _ = labelled_windows(readings, recordings, "train")
    f = features(x)
    model = train(f, y)
    q = integer_model(model, f.min(0), f.max(0))
    assert all(-127 <= w <= 127 for row in q["weights"] for w in row)
    assert accumulator_bits(q) <= 32                       # no sum can overflow an int32 accumulator
    tx, _, _ = labelled_windows(readings, recordings, "test")
    rows = features(tx[::10])
    plain = [classify_int(q, to_codes(q, r)) for r in rows.tolist()]
    codes = np.clip(np.round((rows - q["lo"]) / q["step"]), 0, 255).astype(np.int64)
    reference = np.argmax(codes @ np.array(q["weights"]) + np.array(q["bias"]), 1)
    assert plain == reference.tolist()                     # plain Python and NumPy integers agree exactly
    assert (reference == classify(model, rows)).mean() >= 0.97


def test_the_power_budget_adds_up_and_frequent_messages_cost_days():
    hourly = budget(60)
    assert set(hourly) == {"processor computing", "processor asleep", "accelerometer", "radio sending", "radio asleep"}
    assert hourly["radio sending"] == pytest.approx(POWER["radio_ma"] * POWER["radio_s"] / 3600)
    assert battery_days({"all": 1.0}) == pytest.approx(POWER["battery_mah"] * POWER["usable"] / 24)
    assert 7 <= battery_days(hourly) <= 9                 # a week between charges, with the assumed parts
    assert battery_days(budget(5)) < battery_days(hourly) / 2
    assert battery_days(budget(60, ops_per_window=0)) > battery_days(hourly)


def test_rollout_stages_are_stable_and_nested_and_the_canary_needs_running_tags():
    fleet = [f"tag-{i:03d}" for i in range(1000)]
    five = {t for t in fleet if in_stage(t, 5)}
    quarter = {t for t in fleet if in_stage(t, 25)}
    assert five <= quarter and 25 <= len(five) <= 80 and 200 <= len(quarter) <= 300
    assert all(in_stage(t, 100) for t in fleet) and not any(in_stage(t, 0) for t in fleet)
    assert {t for t in fleet if in_stage(t, 5)} == five                       # same answer every time
    assert {t for t in fleet if in_stage(t, 5, salt="v3")} != five           # a new update draws a new canary
    good = [("new", 100, 99)] * 10
    assert canary_decision(good) == "promote"
    assert canary_decision([("new", 100, 90)] * 10) == "rollback"
    assert canary_decision(good[:9]) == "wait"
    assert canary_decision(good[:9] + [("old", 100, 100)] * 5) == "wait"    # tags that did not update are not evidence


def two_activity_model():
    x = np.array([features(walking(steps_per_second=s)[None])[0] for s in rng.uniform(1.6, 2.4, 30)]
                 + [features(resting()[None])[0] for _ in range(30)])
    return release(train(x, np.array([0] * 30 + [5] * 30), steps=300), x)


def test_a_released_model_carries_its_fingerprint_and_a_changed_file_is_refused(tmp_path):
    model = two_activity_model()
    assert model["id"] == model_id(model) and len(model["standardise"]["mean"]) == len(FEATURES)
    path = tmp_path / "model.json"
    path.write_text(json.dumps(model))
    assert load_model(path) == model
    for change, reason in ((lambda m: m["bias"].__setitem__(0, m["bias"][0] + 0.01), "fingerprint"),
                           (lambda m: m["weights"].pop(), "weights must be"),
                           (lambda m: m["weights"][0].__setitem__(0, float("nan")), "NaN"),
                           (lambda m: m["activities"].reverse(), "activities")):
        edited = json.loads(json.dumps(model))
        change(edited)
        path.write_text(json.dumps(edited))
        with pytest.raises(ValueError, match=reason):
            load_model(path)


def test_the_shipped_model_is_what_training_gives():
    shipped = load_model(HERE / "model.json")
    readings, recordings = load_motion(HERE / "motion.json")
    x, y, _ = labelled_windows(readings, recordings, "train")
    f = features(x)
    again = release(train(f, y), f)
    assert np.allclose(again["weights"], shipped["weights"], atol=1e-4)
    tx, _, _ = labelled_windows(readings, recordings, "test")
    assert (classify(again, features(tx)) == classify(shipped, features(tx))).all()


def test_the_device_code_uses_no_numpy_and_its_guard_matches_the_reference():
    for fn in (features_plain, classify_plain, check_window_plain, Tag):
        assert "np." not in inspect.getsource(fn)
    for w in (resting(), walking(), np.tile([0.1, -0.2, 0.98], (128, 1)), np.clip(walking() * 4, -2, 2), resting() * 0.1):
        assert check_window_plain(w.tolist()) == check_window(w)


def test_the_tag_counts_the_same_minutes_however_its_readings_arrive():
    model = two_activity_model()
    stream = np.vstack([walking(64 * 30), resting(64 * 25), np.tile([0.1, -0.2, 0.98], (64 * 5, 1)), walking(64 * 10)])
    reference = summarise(model, stream)
    tag = Tag("tag-01", model)
    rows, start = stream.tolist(), 0
    while start < len(rows):                                     # chunks of 1 to 99 readings, as a sensor's buffer
        size = int(rng.integers(1, 100))
        tag.feed(rows[start:start + size])
        start += size
    tag.report()
    sent = json.loads(tag.outbox[-1][1])
    assert sent["minutes"] == pytest.approx(reference["minutes"], abs=0.05)     # the tag rounds to 0.01 minute
    assert sent["refused"] == reference["refused"] and sent["model"] == model["id"]


def test_reports_survive_a_lossy_link_and_are_counted_once():
    model = two_activity_model()
    stream = np.vstack([walking(50 * 150), resting(50 * 150)])            # 5 minutes, reported every minute
    tag, store, stats = simulate(model, stream, report_seconds=60, loss=0.3, seed=1)
    assert stats["messages"] == 5 and stats["lost"] == 0 and stats["attempts"] > stats["messages"]
    assert sorted(store) == [("tag-01", hour) for hour in range(5)]
    assert store == {("tag-01", json.loads(p)["hour"]): json.loads(p) for _, p in tag.outbox}
    sent = sum(sum(json.loads(p)["minutes"].values()) for _, p in tag.outbox)
    assert sent == pytest.approx((len(stream) - 64) / 50 / 60, abs=0.05)   # every window counted once


def test_personalisation_is_kept_only_if_it_helps_on_recordings_it_never_saw():
    readings, recordings = load_motion(HERE / "motion.json")
    model = load_model(HERE / "model.json")
    mine = [r for r in recordings if r["person"] == 9]
    calibrate = [r for a in ACTIVITIES for r in [q for q in mine if q["activity"] == a][:2]]
    check = [r for a in ACTIVITIES for r in [q for q in mine if q["activity"] == a][2:3]]
    cx, cy, _ = labelled_windows(readings, calibrate)
    kx, ky, _ = labelled_windows(readings, check)
    chosen, before, after = personal_or_global(model, (features(cx), cy), (features(kx), ky))
    assert after > before and chosen["base"] == model["id"] and chosen["id"] != model["id"]
    assert personal_or_global(model, (features(cx), cy), (features(kx), ky), margin=0.5)[0] is model
    assert personalise(model, features(cx), cy)["id"] == chosen["id"]       # the same update every time
