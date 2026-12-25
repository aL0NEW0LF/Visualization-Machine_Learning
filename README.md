# Bearing fault diagnosis from vibration signals

Worn bearings are a common cause of breakdowns in rotating machines. This project reads
the vibration of a bearing over its lifetime and predicts its condition: healthy, or
failing with an outer race, inner race or ball fault.

It covers the full path from raw sensor files to a trained classifier: feature extraction,
visualization, two recurrent neural networks (SimpleRNN and LSTM) and their evaluation.

**Stack:** Python, TensorFlow/Keras, pandas, NumPy, scikit-learn, Matplotlib

![RMS vibration of every bearing over the three tests](docs/images/rms_over_time.png)

*Vibration level of the 12 bearings until failure. The failing bearings are in color.*

## Results

### Saved models on all 12 bearings

| Model | Correct | Accuracy | Macro F1 |
|---|---|---|---|
| LSTM | 12 of 12 | 100% | 1.00 |
| SimpleRNN | 11 of 12 | 91.7% | 0.90 |

The SimpleRNN's one mistake is a healthy bearing classified as a ball fault. These scores
include bearings the models were trained on, so they show how well the models fit the
data, not how they would do on a new machine.

### Bearings the models have never seen

`cross_validate.py` tests each bearing on models trained without it. **Scores for this test
are not available yet.** The inner race and ball faults each occur on a single bearing, so
they cannot be tested this way: without that bearing, there is no example to learn from.

## Data

The [IMS bearing dataset](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/)
(University of Cincinnati, published by NASA) contains three run-to-failure tests. In each
one, four bearings ran at 2,000 RPM under a 6,000 lb load, and one second of vibration was
recorded at 20 kHz, usually every 10 minutes.

| Test | Recordings per bearing | Sensors per bearing | Faults at the end of the test |
|---|---|---|---|
| 1 | 2,156 | 2 (x and y axes) | Bearing 3: inner race, bearing 4: ball |
| 2 | 984 | 1 | Bearing 1: outer race |
| 3 | 6,324 | 1 | Bearing 3: outer race |

## How it works

1. **Extract features.** Each one-second recording (20,480 samples) is reduced to 10
   indicators per sensor: max, min, mean, variance, standard deviation, RMS, skewness,
   kurtosis, crest factor and form factor. This turns several GB of raw text into 1.8 MB.
2. **Find the failure phase.** The indicators change sharply when a fault develops. The
   start of each failure phase was read off plots such as the one above and the
   [kurtosis plot](docs/images/kurtosis_over_time.png).
3. **Balance the classes.** Most bearings are healthy, so training tries each way of
   picking a small set of healthy bearings and keeps the model with the lowest training loss.
4. **Classify the sequence.** One recurrent layer of 64 units reads the history of a
   bearing and a softmax layer outputs the four classes. Test 1 has twice as many features
   per bearing, so it has its own model.

The SimpleRNN is trained on runs split into a healthy and a failure phase. The LSTM is
trained on complete runs.

## Run it

The extracted features and trained models are in the repository, so no download is needed.
Use Python 3.11.

```bash
pip install -r requirements.txt

python -m bearing_diagnosis.evaluate          # score the saved models
python -m bearing_diagnosis.plots             # redraw the figures
python -m pytest                              # run the tests
```

To retrain or repeat the test on unseen bearings (slow on a CPU):

```bash
python -m bearing_diagnosis.train --architecture lstm --group single_axis
python -m bearing_diagnosis.cross_validate --architecture lstm
```

To rebuild the features, download and extract the IMS archive so that one folder contains
`1st_test`, `2nd_test` and `4th_test/txt`, then run:

```bash
python -m bearing_diagnosis.features --raw-dir path/to/that/folder
```

## Project layout

```
bearing_diagnosis/
  config.py           bearings, labels and paths
  features.py         raw recordings -> indicators
  dataset.py          sequences and training examples
  model.py            SimpleRNN and LSTM definitions
  train.py            training and model selection
  evaluate.py         scores of the saved models
  cross_validate.py   scores on unseen bearings
  plots.py            figures
data/features/        extracted indicators
models/               trained models
results/              predictions behind the tables above
tests/                automated tests
```

## Background

Final-year project for a bachelor's degree in information systems and digital
transformation at the Faculty of Sciences and Techniques of Settat (Hassan 1st University,
Morocco), defended in June 2023 and carried out by a team of two. The code was later
restructured, and the test on unseen bearings was added.
