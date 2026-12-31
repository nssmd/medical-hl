# Does Time Series Classification Need Neural Networks?

**Heuristic Learning Algorithms for Medical Time Series Classification**  
Zimo Wen and Yifei Shen  
Zhongguancun Academy · Zhongguancun Institute of Artificial Intelligence, Beijing, China

A language model writes and revises a learning algorithm offline. The resulting Python program fits training records and scores new time series using signal statistics, fixed filters and kernel methods. No language model or trained neural network is invoked by the archive classifier.

| Evaluation | HL | HIVE-COTE 2.0 | InceptionTime | ResNet |
|---|---:|---:|---:|---:|
| 18 datasets, original splits | **82.28%** | 81.60% | — | — |
| 10 single-channel datasets, original splits | 95.96% | **96.36%** | 95.26% | 85.98% |
| 7 ECG datasets, 30 splits each | **96.475%** | 96.375% | 94.027% | 91.905% |

Means give equal weight to datasets. Both smaller panels are subsets of the first. A dash indicates incomplete coverage. Earlier development saw aggregate public scores. The repeated splits reuse recordings.

## Try the classifier

Use Python 3.12 and install a CUDA build of PyTorch for your driver, then run the following commands from the repository root.

~~~bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python verify.py
~~~

The tests and aggregate checks run without downloading datasets. Training requires a CUDA device. For a first GPU run, place the original [ECG200 zip](https://www.timeseriesclassification.com/aeon-toolkit/ECG200.zip) in a local data directory.

~~~bash
python -m benchmarks.replay --data data --archive ECG200
~~~

The recorded count is 90 correct predictions on 100 test records. [Reproduction instructions](docs/reproduction.md) cover the full original panel and the 210 ECG fits.

~~~python
import torch
import hl23

# train and query have shape (records, channels, time).
# Labels are integers 0 through C-1. All inputs must be finite.
x = torch.as_tensor(train, dtype=torch.float32, device="cuda")
y = torch.as_tensor(labels, dtype=torch.long, device="cuda")
q = torch.as_tensor(query, dtype=torch.float32, device="cuda")
torch.manual_seed(8021)
state = hl23.fit(x, y)
classes = hl23.predict(q, state).argmax(dim=1)
~~~

For exact benchmark replication, use the evaluator. It reproduces the training order, seeds and precision settings from the study.

## What is in this repository?

- [Frozen R23 learner](hl23/model.py). The [single-channel branch](hl23/univariate.py) combines aligned waveforms with distributions of delayed changes. Only binary multichannel data invoke the 12-program vote.
- [Benchmark runners](benchmarks) and [aggregate measurements](results). Each GPU replay checks its number of correct predictions against the saved experiment.
- [ICU extensions](icu). These use separate programs and outcome definitions. The pneumonia and mortality examples include reproduction commands. Sepsis and remaining stay include model components.
- [Editable figures](figures). The heart is a conceptual illustration. The experiments use numerical time series.
- [Benchmark methodology](docs/reproduction.md), including public sources, score units and the scope of the checks.

The release contains the resulting algorithms and evaluation code. The archive evaluation runs locally without any language-model service. The experimental setup follows the executable learning algorithm idea in [Jiayi Weng's essay](https://trinkle23897.github.io/beating-neural-nets/).

The code is available under the [MIT License](LICENSE). Data providers retain their original distribution terms. No clinical records, patient identifiers, pretrained weights or individual predictions are distributed. Research use only. The output scores have no clinical validation.
