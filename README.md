# Intambwe

> **Lab Academy starter.** This is the tested reference build of Edge AI Labs for AI Engineers, Lab 13:
> [Lab 13: ship it](https://claudistack.vercel.app/learn/edge-ai-labs/lab-13-ship-it). Start your own copy with **Use this template** above, or:
>
> ```bash
> gh repo create my-intambwe --template HEKNOWSME/lab-academy-intambwe --public --clone
> ```
>
> Then follow the lesson: run the tests, push, and watch GitHub Actions go green. Make it yours by changing
> one thing the lesson's *Your project* asks for, and keep the tests passing.

*Intambwe* means "step" in Kinyarwanda. It is a waist-worn motion tag for a community physiotherapy programme: an accelerometer read 50 times a second, six activities recognised on the tag, and only minutes per activity sent to the clinic, once an hour.

```text
$ python intambwe.py summary motion.json model.json 9
intambwe/tag-09/hourly {"hour":0,"model":"efbd23262d44","minutes":{"walking":2.4,"upstairs":0.1,"downstairs":1.1,"sitting":1.8,"standing":0.3,"lying":1.1},"refused":{}}
```

The readings never leave the tag. Each 2.56 s window becomes 18 cheap numbers (gravity direction, movement size, jerk, rhythm, axis correlations), and a linear model of 114 numbers picks the activity. The device code (`features_plain`, `classify_plain`, `check_window_plain`, `Tag`) uses plain Python only, so it can run where NumPy cannot, such as MicroPython on an ESP32-class board; the tests check it against the NumPy reference.

## Run it

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
pytest -q                          # 20 passed
python intambwe.py evaluate motion.json model.json --gate 0.85
python intambwe.py simulate motion.json model.json 9 --report-seconds 60 --loss 0.2
python intambwe.py train motion.json model.json     # retrains: the same answers as the shipped model
```

`motion.json` holds the course's rebuilt UCI HAR recordings (3.9 MB). Exit code 0 means success; 1 means the model file was refused or the accuracy is below `--gate`, with the reason on the error stream; 2 means an unknown person.

## What the tag does

| Piece | Where | What it guarantees |
|---|---|---|
| Windows and features | `windows`, `features`, `features_plain` | 128 readings every 64, the same 18 numbers in NumPy and in plain Python |
| Sensor guard | `check_window`, `check_window_plain` | Stuck, saturated and gravity-less windows are refused and counted, never classified |
| Device loop | `Tag` | Readings may arrive in chunks of any size; the windows keep their overlap, so the minutes are the same however the stream is chopped |
| Messages | `message`, `receive` | One compact JSON summary per period; a message delivered twice is stored once |
| Released model | `release`, `model_id`, `load_model` | Each model file carries a fingerprint of its content; a tag refuses a file that was changed, has the wrong shape or contains NaN |
| Personalisation | `personalise`, `personal_or_global` | A patient's labelled recordings tune the model on the tag, and the result is kept only if it beats the released model on a recording it never saw |
| Updates | `in_stage`, `canary_decision` | Stable, nested rollout stages; a canary of tags running the new model with the old one in shadow decides |
| Simulator | `deliver`, `simulate` | The device loop over a link that loses packets, with QoS 1 resends, against the idempotent server |

## Releasing a model

1. `python intambwe.py train motion.json model.json` writes the model with its training standardisation and its `id`.
2. `python intambwe.py evaluate ... --gate 0.85` must pass on the people never trained on. The workflow runs it on every push.
3. Install it in shadow on a canary (`in_stage(tag, 5, salt=<id>)`): the tags run both models and report how often they agree. `canary_decision` promotes at 97 % agreement over at least 10 running tags, and rolls back otherwise.
4. Widen to 25 % and 100 % with the same salt. Summaries carry the model `id`, so the clinic always knows which model counted which minutes.

## Model card

**Intended use.** Minutes per activity per hour for adults in a supervised physiotherapy programme, as a rough record of how much a patient walks, climbs stairs, sits, stands and lies down between visits. **Not** for diagnosis, fall detection or any alarm, and not for judging a patient's effort or adherence without a conversation.

**Data.** [Human Activity Recognition Using Smartphones](https://archive.ics.uci.edu/dataset/240) (Anguita et al. 2013, UCI, CC BY 4.0): 30 volunteers aged 19–48 with a phone on the waist, six activities in a laboratory, accelerometer at 50 Hz. The course rebuilds 857 continuous recordings (3.97 hours) from the dataset's overlapping windows and keeps its split by person: 21 people for training (7,352 windows), 9 for testing (2,947 windows).

**Model.** Softmax regression on 18 features, trained by gradient descent from zeros (2,000 steps, no random numbers), with the standardisation folded into 114 weights. Model `efbd23262d44`.

**Results on the 9 people never trained on.**

| Measure | Result |
|---|---|
| Accuracy over all test windows | 86.1 % (2,947 windows) |
| Accuracy per person | 57.8 % to 99.5 %: for one person sitting looks like standing, for another stair climbing looks like walking |
| Integer version (8-bit codes, Level 10 Lab 6) | 87.0 %, the same answer as the float model on 98.2 % of windows |
| Personalised on 2 recordings per activity, checked on a third | 77.9 % → 83.9 % on later recordings; worst person 22.9 % → 30.2 % |
| Battery, hourly reports (typical datasheet figures, not measured) | about 7.9 days on a 500 mAh cell |

**Limits.**

- **A laboratory is not a home.** Volunteers aged 19–48 performed scripted activities with a phone in a belt pouch. Older patients, walking aids and a clip-on tag worn at another angle change the signal: measure on a few patients before trusting the minutes.
- **Per person, not on average.** Some people's sitting and standing, or stairs and walking, look alike to the model. Report minutes with that warning until a patient's own recordings have been checked.
- **Six activities only.** Anything else (cycling, a bus ride, transfers to a wheelchair) is counted as one of the six.
- **Windows near a change of activity mix both.** Minutes are counted per 1.28 s, so short activities are blurred.
- **The power figures are assumptions** from typical datasheets; replace them with your parts and a bench measurement.
