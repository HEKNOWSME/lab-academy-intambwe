"""Intambwe ("step" in Kinyarwanda): a waist-worn motion tag that logs what its wearer did, on the device.

    python intambwe.py train motion.json model.json           # train on the HAR training people, release the model
    python intambwe.py evaluate motion.json model.json --gate 0.85   # accuracy on the 9 people never trained on
    python intambwe.py summary motion.json model.json 9       # the hourly message for one person's recordings
    python intambwe.py simulate motion.json model.json 9 --report-seconds 60 --loss 0.2   # the device, over a bad link

An accelerometer read at 50 Hz (x, y, z in milli-g, gravity included) is cut into windows of 128 readings
(2.56 s) that overlap by half. Each window becomes 18 numbers (gravity direction, movement size, rhythm,
axis correlations), a linear model trained by gradient descent picks one of six activities, and the device
sends only minutes per activity: a few dozen bytes an hour instead of 1 MB of readings.

The device path (`features_plain`, `classify_plain`) uses plain Python only (lists, math), so it runs where
NumPy does not, such as MicroPython on an ESP32; tests check it against the NumPy reference. A guard refuses
windows a working sensor cannot produce (stuck, saturated, or not feeling gravity).

A released model carries a fingerprint of its content (`model_id`); tags refuse a file that does not match it.
`Tag` is the device loop (readings in chunks, windows that keep their overlap, a report per period) and
`simulate` runs it over a lossy link to an idempotent server.
"""
from __future__ import annotations

import argparse
import base64
import json
import math
import sys
import zlib
from pathlib import Path

import numpy as np

# ---------- settings
ACTIVITIES = ["walking", "upstairs", "downstairs", "sitting", "standing", "lying"]
SIZE, STEP, RATE = 128, 64, 50
LAGS = (4, 8, 16, 25)
FEATURES = (["gravity x", "gravity y", "gravity z", "spread x", "spread y", "spread z", "spread of size",
             "jerk x", "jerk y", "jerk z", "size range"] + [f"rhythm {lag / RATE:.2f} s" for lag in LAGS]
            + ["correlation xy", "correlation xz", "correlation yz"])


# ---------- read
def load_motion(path):
    """Readings (n x 3, in g) and the recordings: {"person", "activity", "har_split", "start", "readings"}."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    raw = np.frombuffer(zlib.decompress(base64.b64decode(data["acc"])), dtype="<i2").reshape(-1, 3)
    return raw.astype(np.float64) / 1000, data["recordings"]


def windows(stream, size=SIZE, step=STEP):
    """Windows of `size` readings every `step` readings (a stream shorter than one window gives none)."""
    starts = range(0, len(stream) - size + 1, step)
    return np.array([stream[s:s + size] for s in starts]).reshape(-1, size, stream.shape[1])


def labelled_windows(readings, recordings, split=None):
    """Windows of every recording (of one HAR split, if given), with activity numbers and people."""
    xs, ys, people = [], [], []
    for r in recordings:
        if split is not None and r["har_split"] != split:
            continue
        w = windows(readings[r["start"]:r["start"] + r["readings"]])
        xs.append(w)
        ys += [ACTIVITIES.index(r["activity"])] * len(w)
        people += [r["person"]] * len(w)
    return np.concatenate(xs), np.array(ys), np.array(people)


# ---------- calibrate
def calibration(still):
    """The rotation (3 x 3) that turns gravity, read while the wearer stands still, onto +x: the axis
    the model was trained with. Tags are clipped on at any angle; a few seconds standing fixes the tilt
    (not the turn around gravity, which standing still cannot reveal)."""
    a = np.asarray(still, dtype=float).mean(0)
    a = a / np.linalg.norm(a)
    v, c = np.cross(a, [1.0, 0.0, 0.0]), a[0]
    s = np.linalg.norm(v)
    if s < 1e-9:
        return np.eye(3) if c > 0 else np.diag([-1.0, -1.0, 1.0])
    k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + k + k @ k * ((1 - c) / s ** 2)


def rotate(readings, rotation):
    """Readings (n x 3) as a tag turned by `rotation` would report them."""
    return np.asarray(readings) @ np.asarray(rotation).T


# ---------- features
def features(w):
    """The 18 numbers of each window (w: windows x readings x 3, in g)."""
    size = np.linalg.norm(w, axis=2)
    mean = w.mean(1)
    spread = w.std(1)
    moving = w - mean[:, None, :]
    out = [mean / np.linalg.norm(mean, axis=1, keepdims=True), spread, size.std(1)[:, None],
           np.abs(np.diff(w, axis=1)).mean(1),
           (np.percentile(size, 90, axis=1) - np.percentile(size, 10, axis=1))[:, None]]
    centred = size - size.mean(1, keepdims=True)
    for lag in LAGS:
        out.append(((centred[:, lag:] * centred[:, :-lag]).mean(1) / (centred.var(1) + 1e-9))[:, None])
    for i, j in ((0, 1), (0, 2), (1, 2)):
        out.append(((moving[:, :, i] * moving[:, :, j]).mean(1) / (spread[:, i] * spread[:, j] + 1e-9))[:, None])
    return np.hstack(out)


# ---------- model
def train(x, y, steps=2000, lr=0.5, decay=1e-3):
    """Softmax regression by gradient descent from zeros, on standardised features."""
    mean, scale = x.mean(0), x.std(0) + 1e-9
    z = (x - mean) / scale
    target = np.eye(len(ACTIVITIES))[y]
    w, b = np.zeros((x.shape[1], len(ACTIVITIES))), np.zeros(len(ACTIVITIES))
    for _ in range(steps):
        logits = z @ w + b
        p = np.exp(logits - logits.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        g = (p - target) / len(z)
        w -= lr * (z.T @ g + decay * w)
        b -= lr * g.sum(0)
    # fold the standardisation into the weights: the device multiplies raw features directly
    return {"version": 1, "activities": ACTIVITIES, "features": FEATURES,
            "weights": (w / scale[:, None]).round(6).tolist(), "bias": (b - (mean / scale) @ w).round(6).tolist()}


def classify(model, x):
    """Activity numbers for feature rows (NumPy reference)."""
    return np.argmax(x @ np.array(model["weights"]) + np.array(model["bias"]), axis=1)


# ---------- device
def features_plain(window):
    """The same 18 numbers for one window given as a list of (x, y, z) in g, with plain Python only."""
    n = len(window)
    axes = [[r[a] for r in window] for a in range(3)]
    mean = [sum(a) / n for a in axes]
    spread = [math.sqrt(sum((v - m) ** 2 for v in a) / n) for a, m in zip(axes, mean)]
    size = [math.sqrt(x * x + y * y + z * z) for x, y, z in window]
    size_mean = sum(size) / n
    centred = [s - size_mean for s in size]
    size_var = sum(c * c for c in centred) / n
    norm = math.sqrt(sum(m * m for m in mean))
    ordered = sorted(size)

    def percentile(q):                       # linear interpolation, as numpy.percentile
        pos = (n - 1) * q / 100
        low = int(pos)
        high = min(low + 1, n - 1)
        return ordered[low] + (ordered[high] - ordered[low]) * (pos - low)

    out = [m / norm for m in mean] + spread + [math.sqrt(size_var)]
    out += [sum(abs(a[k + 1] - a[k]) for k in range(n - 1)) / (n - 1) for a in axes]
    out.append(percentile(90) - percentile(10))
    for lag in LAGS:
        out.append(sum(centred[k + lag] * centred[k] for k in range(n - lag)) / (n - lag) / (size_var + 1e-9))
    for i, j in ((0, 1), (0, 2), (1, 2)):
        cov = sum((axes[i][k] - mean[i]) * (axes[j][k] - mean[j]) for k in range(n)) / n
        out.append(cov / (spread[i] * spread[j] + 1e-9))
    return out


def classify_plain(model, row):
    """The activity number for one feature row, with plain Python only."""
    scores = [b + sum(f * w[k] for f, w in zip(row, model["weights"])) for k, b in enumerate(model["bias"])]
    return scores.index(max(scores))


# ---------- integer
def integer_model(model, lo, hi, bits=8):
    """The model for chips without floating point. Each feature becomes a code from 0 to 255 between `lo` and
    `hi` (ranges calibrated on training windows). The step of each code is folded into the weights, which then
    share one scale and are stored as integers from -(2^(bits-1) - 1) to 2^(bits-1) - 1; the bias is an integer
    in the same scale. The scale itself is not stored: the largest sum wins whatever it is."""
    w, b = np.array(model["weights"]), np.array(model["bias"])
    lo, hi = np.asarray(lo, dtype=float), np.asarray(hi, dtype=float)
    step = np.where(hi > lo, (hi - lo) / 255, 1.0)
    per_code = step[:, None] * w                       # what one code unit of each feature adds to each score
    top = 2 ** (bits - 1) - 1
    scale = np.abs(per_code).max() / top
    return {"version": model["version"], "activities": model["activities"], "bits": bits,
            "lo": lo.tolist(), "step": step.tolist(),
            "weights": np.clip(np.round(per_code / scale), -top, top).astype(int).tolist(),
            "bias": np.round((b + lo @ w) / scale).astype(int).tolist()}


def to_codes(qmodel, row):
    """The 8-bit code of each feature (plain Python)."""
    return [max(0, min(255, round((f - a) / s))) for f, a, s in zip(row, qmodel["lo"], qmodel["step"])]


def classify_int(qmodel, codes):
    """The activity number from feature codes, with integer arithmetic only (plain Python)."""
    scores = [b + sum(c * w[k] for c, w in zip(codes, qmodel["weights"])) for k, b in enumerate(qmodel["bias"])]
    return scores.index(max(scores))


def accumulator_bits(qmodel, code_max=255):
    """The bits a signed accumulator needs so that no sum can overflow, for any codes from 0 to `code_max`."""
    worst = max(abs(b) + sum(code_max * abs(w[k]) for w in qmodel["weights"]) for k, b in enumerate(qmodel["bias"]))
    return worst.bit_length() + 1


# ---------- guard
def check_window(window, full_scale=2.0):
    """Why a window cannot come from a working sensor worn on a body, or None. `window` in g, readings x 3."""
    w = np.asarray(window)
    if (np.abs(w) >= full_scale - 1e-3).mean() > 0.05:
        return "saturated: readings stuck at the sensor's limit"
    if (np.diff(w, axis=0) == 0).all(axis=1).mean() > 0.5:
        return "stuck: the same reading repeated"
    gravity = np.linalg.norm(w.mean(0))
    if not 0.6 < gravity < 1.4:
        return f"no gravity: average size {gravity:.2f} g, expected about 1 g"
    return None


# ---------- summary
def summarise(model, stream, hour_start=0, rotation=None):
    """Minutes per activity (each window counts for its new half: 64 readings, 1.28 s) and refused windows.
    `rotation`, from calibration(), turns the readings to the orientation the model was trained with."""
    minutes, refused = {a: 0.0 for a in ACTIVITIES}, {}
    if rotation is not None:
        stream = rotate(stream, rotation)
    for w in windows(stream):
        reason = check_window(w)
        if reason:
            key = reason.split(":")[0]
            refused[key] = refused.get(key, 0) + 1
            continue
        minutes[ACTIVITIES[classify_plain(model, features_plain(w.tolist()))]] += STEP / RATE / 60
    return {"hour": hour_start, "model": model.get("id", model["version"]),
            "minutes": {a: round(m, 1) for a, m in minutes.items() if m > 0}, "refused": refused}


def message(device, summary):
    """The MQTT topic and the compact JSON payload the tag publishes once an hour."""
    return f"intambwe/{device}/hourly", json.dumps(summary, separators=(",", ":"))


# ---------- power
# Typical datasheet figures for an ESP32-class board, a MEMS accelerometer and an LTE-M modem, and a guess at
# MicroPython's speed. They are assumptions: replace them with your parts' datasheets and a bench measurement.
POWER = {"battery_mah": 500, "usable": 0.8,      # a small LiPo cell; the last 20 % is not usable
         "awake_ma": 20.0, "asleep_ma": 0.8,      # processor computing / in light sleep between windows
         "sensor_ma": 0.5,                        # accelerometer sampling at 50 Hz
         "radio_ma": 120.0, "radio_s": 8.0,       # one message: attach, send, acknowledgement, idle timer
         "radio_asleep_ma": 0.005,
         "ops_per_s": 200_000}                    # MicroPython: simple operations a second
OPS_PER_WINDOW = 7_192 + 108                      # the features and the linear model, counted in Lab 4


def budget(report_minutes=60, ops_per_window=OPS_PER_WINDOW, power=POWER):
    """The average current in mA of each part of the tag, from the share of time it is on."""
    awake = min(1.0, ops_per_window * RATE / STEP / power["ops_per_s"])   # a window every STEP readings
    radio = min(1.0, power["radio_s"] / (report_minutes * 60))
    return {"processor computing": power["awake_ma"] * awake,
            "processor asleep": power["asleep_ma"] * (1 - awake),
            "accelerometer": power["sensor_ma"],
            "radio sending": power["radio_ma"] * radio,
            "radio asleep": power["radio_asleep_ma"] * (1 - radio)}


def battery_days(parts, power=POWER):
    """Days on one charge for a budget of average currents in mA."""
    return power["battery_mah"] * power["usable"] / sum(parts.values()) / 24


# ---------- updates
def in_stage(device, percent, salt="v2"):
    """Is this tag in the first `percent` % of the fleet for an update? Decided by a hash of the tag's name and the
    update's salt: the same answer on every server restart, and a stage of 25 % contains the stage of 5 %."""
    import hashlib
    bucket = int(hashlib.sha256(f"{salt}:{device}".encode()).hexdigest()[:8], 16) % 10_000
    return bucket < percent * 100


def canary_decision(reports, min_agreement=0.97, min_tags=10):
    """`reports`: one (model version, windows, agreeing windows) per canary tag, from tags that run the new model
    with the old one in shadow. Tags still on the old version do not count. Returns "wait", "promote" or "rollback"."""
    running = [(n, a) for version, n, a in reports if version == "new" and n > 0]
    if len(running) < min_tags:
        return "wait"
    agreement = sum(a for _, a in running) / sum(n for n, _ in running)
    return "promote" if agreement >= min_agreement else "rollback"


# ---------- server
def receive(store, topic, payload):
    """Keep one summary per (tag, hour). A message delivered twice (MQTT QoS 1 resends until it is
    acknowledged) replaces the first copy instead of adding to it."""
    device = topic.split("/")[1]
    summary = json.loads(payload)
    store[(device, summary["hour"])] = summary
    return store


def total_minutes(store, device):
    """Minutes per activity over every hour received from one tag."""
    out = {}
    for (d, _), summary in store.items():
        if d == device:
            for activity, m in summary["minutes"].items():
                out[activity] = round(out.get(activity, 0) + m, 1)
    return out


# ---------- release
def model_id(model):
    """A fingerprint of everything that decides the answers: two files with the same id classify identically,
    and a file edited after release no longer matches its id. Version numbers are chosen by people; this is not."""
    import hashlib
    keys = ("version", "activities", "features", "weights", "bias", "standardise")
    content = json.dumps({k: model[k] for k in keys if k in model}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(content.encode()).hexdigest()[:12]


def release(model, train_features):
    """The model as it is put on tags: with the training standardisation (personalisation on the tag needs it)
    and its fingerprint."""
    f = np.asarray(train_features)
    out = {**model, "standardise": {"mean": f.mean(0).round(6).tolist(), "scale": (f.std(0) + 1e-9).round(6).tolist()}}
    out.pop("id", None)
    return {**out, "id": model_id(out)}


def load_model(path):
    """A released model, or ValueError with the reason a tag must refuse it."""
    model = json.loads(Path(path).read_text(encoding="utf-8"))
    if model.get("activities") != ACTIVITIES or model.get("features") != FEATURES:
        raise ValueError("activities or features differ from the ones this code computes")
    w, b = model.get("weights"), model.get("bias")
    if (not isinstance(w, list) or len(w) != len(FEATURES) or any(len(row) != len(ACTIVITIES) for row in w)
            or not isinstance(b, list) or len(b) != len(ACTIVITIES)):
        raise ValueError(f"weights must be {len(FEATURES)} x {len(ACTIVITIES)} and the bias {len(ACTIVITIES)} numbers")
    if not all(math.isfinite(v) for v in [*b, *(v for row in w for v in row)]):
        raise ValueError("weights contain NaN or infinity")
    if model.get("id") != model_id(model):
        raise ValueError(f"fingerprint {model.get('id')} does not match the content ({model_id(model)}): "
                         "the file was changed after release")
    return model


def personalise(model, x, y, steps=200, lr=0.1, pull=0.05):
    """Gradient steps on one person's labelled windows, from the released weights and pulled back toward them
    (Lab 12). Runs on the tag: the windows never leave it. The result is a new model with its own id."""
    mean, scale = np.array(model["standardise"]["mean"]), np.array(model["standardise"]["scale"])
    W, b = np.array(model["weights"]), np.array(model["bias"])
    w0, b0 = W * scale[:, None], b + mean @ W                    # the same model on standardised features
    w, c = w0.copy(), b0.copy()
    z, target = (np.asarray(x) - mean) / scale, np.eye(len(ACTIVITIES))[y]
    for _ in range(steps):
        logits = z @ w + c
        p = np.exp(logits - logits.max(1, keepdims=True))
        g = (p / p.sum(1, keepdims=True) - target) / len(z)
        w -= lr * (z.T @ g + pull * (w - w0))
        c -= lr * (g.sum(0) + pull * (c - b0))
    out = {**model, "weights": (w / scale[:, None]).round(6).tolist(), "bias": (c - (mean / scale) @ w).round(6).tolist(),
           "base": model["id"]}
    out.pop("id")
    return {**out, "id": model_id(out)}


def personal_or_global(model, calibrate, check, margin=0.0):
    """Personalise on `calibrate` (features, activities) and keep the result only if it beats the released model
    by at least `margin` on `check`: labelled recordings the update never saw. Returns (model, before, after)."""
    mine = personalise(model, *calibrate)
    before = float((classify(model, check[0]) == check[1]).mean())
    after = float((classify(mine, check[0]) == check[1]).mean())
    return (mine if after >= before + margin else model), before, after


# ---------- tag
def check_window_plain(window, full_scale=2.0):
    """check_window with plain Python only, for the tag: `window` is a list of (x, y, z) in g."""
    n = len(window)
    if sum(abs(v) >= full_scale - 1e-3 for r in window for v in r) / (3 * n) > 0.05:
        return "saturated: readings stuck at the sensor's limit"
    if sum(tuple(window[k + 1]) == tuple(window[k]) for k in range(n - 1)) / (n - 1) > 0.5:
        return "stuck: the same reading repeated"
    gravity = math.sqrt(sum((sum(r[a] for r in window) / n) ** 2 for a in range(3)))
    if not 0.6 < gravity < 1.4:
        return f"no gravity: average size {gravity:.2f} g, expected about 1 g"
    return None


class Tag:
    """The device as it runs: readings arrive in chunks of any size (whatever the sensor's buffer held when the tag
    woke up). A window is classified as soon as its 128th reading arrives, and the last 64 readings are kept for the
    next window, so the windows are the same however the stream is chopped. Every `report_seconds` of readings, the
    minutes so far become a summary in the outbox. Plain Python only."""

    def __init__(self, name, model, report_seconds=3600):
        self.name, self.model = name, model
        self.report_readings = report_seconds * RATE
        self.buffer, self.seen, self.period = [], 0, 0
        self.minutes, self.refused, self.outbox = {}, {}, []

    def feed(self, chunk):
        for reading in chunk:
            self.buffer.append(tuple(reading))
            self.seen += 1
            if len(self.buffer) == SIZE:
                self.classify(self.buffer)
                del self.buffer[:STEP]                   # keep the overlap: the next window starts STEP readings later
            if self.seen % self.report_readings == 0:
                self.report()

    def classify(self, window):
        reason = check_window_plain(window)
        if reason:
            key = reason.split(":")[0]
            self.refused[key] = self.refused.get(key, 0) + 1
            return
        activity = ACTIVITIES[classify_plain(self.model, features_plain(window))]
        self.minutes[activity] = self.minutes.get(activity, 0) + STEP / RATE / 60

    def report(self):
        """Queue the summary of the period that just ended (also called once when the tag is switched off)."""
        summary = {"hour": self.period, "model": self.model.get("id", self.model["version"]),
                   "minutes": {a: round(m, 2) for a, m in self.minutes.items() if m > 0}, "refused": self.refused}
        self.outbox.append(message(self.name, summary))
        self.period, self.minutes, self.refused = self.period + 1, {}, {}


# ---------- simulate
def deliver(store, topic, payload, loss, rng, max_attempts=10):
    """MQTT QoS 1 over a link that loses each packet with probability `loss`: the tag sends until the server's
    acknowledgement arrives. The message or the acknowledgement can be lost, so the server may receive a copy
    twice. Returns (attempts, acknowledged)."""
    for attempt in range(1, max_attempts + 1):
        if rng.random() >= loss:                         # the message arrives
            receive(store, topic, payload)
            if rng.random() >= loss:                     # and so does the acknowledgement
                return attempt, True
    return max_attempts, False


def simulate(model, stream, name="tag-01", report_seconds=3600, loss=0.0, seed=0, chunk=50):
    """Feed a recorded stream (readings x 3, in g) to a Tag in chunks, then send each report over a lossy link to a
    server. Returns the tag, the server's store and the delivery counts."""
    rng = np.random.default_rng(seed)
    tag, store = Tag(name, model, report_seconds), {}
    stream = np.asarray(stream).tolist()
    for start in range(0, len(stream), chunk):
        tag.feed(stream[start:start + chunk])
    if tag.seen % tag.report_readings:                   # the last, unfinished period
        tag.report()
    stats = {"messages": len(tag.outbox), "attempts": 0, "lost": 0, "bytes": 0}
    for topic, payload in tag.outbox:
        attempts, acknowledged = deliver(store, topic, payload, loss, rng)
        stats["attempts"] += attempts
        stats["lost"] += not acknowledged
        stats["bytes"] += attempts * len(payload.encode())
    return tag, store, stats


# ---------- cli
def main(argv=None):
    parser = argparse.ArgumentParser(description="Intambwe: activity minutes from a waist-worn accelerometer")
    parser.add_argument("command", choices=["train", "evaluate", "summary", "simulate"])
    parser.add_argument("motion")
    parser.add_argument("model")
    parser.add_argument("person", nargs="?", type=int)
    parser.add_argument("--gate", type=float, default=0.0, help="evaluate: fail (exit 1) below this accuracy")
    parser.add_argument("--report-seconds", type=int, default=3600, help="simulate: seconds of readings per report")
    parser.add_argument("--loss", type=float, default=0.0, help="simulate: share of packets the link loses")
    args = parser.parse_args(argv)
    readings, recordings = load_motion(args.motion)
    if args.command == "train":
        x, y, _ = labelled_windows(readings, recordings, "train")
        f = features(x)
        model = release(train(f, y), f)
        Path(args.model).write_text(json.dumps(model) + "\n", encoding="utf-8")
        print(f"trained on {len(y)} windows; wrote {args.model} (id {model['id']})")
        return 0
    try:
        model = load_model(args.model)
    except (OSError, ValueError) as error:
        print(f"refusing {args.model}: {error}", file=sys.stderr)
        return 1
    if args.command == "evaluate":
        x, y, _ = labelled_windows(readings, recordings, "test")
        accuracy = float((classify(model, features(x)) == y).mean())
        print(json.dumps({"model": model["id"], "windows": len(y), "accuracy": round(accuracy, 4), "gate": args.gate}))
        if accuracy < args.gate:
            print(f"accuracy {accuracy:.1%} is below the gate {args.gate:.1%}", file=sys.stderr)
            return 1
        return 0
    mine = [r for r in recordings if r["person"] == args.person]
    if not mine:
        print(f"no recordings for person {args.person}", file=sys.stderr)
        return 2
    stream = np.concatenate([readings[r["start"]:r["start"] + r["readings"]] for r in mine])
    if args.command == "summary":
        topic, payload = message(f"tag-{args.person:02d}", summarise(model, stream))
        print(topic, payload)
        return 0
    tag, store, stats = simulate(model, stream, f"tag-{args.person:02d}", args.report_seconds, args.loss)
    for topic, payload in tag.outbox:
        print(topic, payload)
    print(json.dumps(stats))
    return 0


if __name__ == "__main__":
    sys.exit(main())
