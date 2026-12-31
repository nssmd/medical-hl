# ICU programs

These programs were developed separately from the fixed-length archive classifier. The measurements are retrospective research results. No patient-level data are distributed. Use each dataset under its own access terms and keep any derived records and fitted states private.

## Pneumonia documentation

Place patient.csv.gz, diagnosis.csv.gz, vitalPeriodic.csv.gz, vitalAperiodic.csv.gz and lab.csv.gz from [eICU Demo 2.0.1](https://physionet.org/content/eicu-crd-demo/2.0.1/) in a local directory. Run from the repository root.

~~~bash
python -m icu.pneumonia.evaluate --data /path/to/eicu-demo
~~~

The evaluator rebuilds the cohort and the full five-fold hospital-grouped evaluation, including selection within each training fold. Only the 27 time series channels and the training labels enter the candidate programs. It prints aggregate metrics. AUROC and average precision are averaged over the five groups. The reference values are 0.767583 and 0.344371 for 1,582 patients. The label uses a documented pneumonia diagnosis in the first day and by ICU discharge. Of 189 positives, 162 were already recorded within the six-hour input window. Excluding these cases gives AUROC 0.701070 and AP 0.071731. This task cannot establish early detection.

## In-hospital mortality

Obtain set-a.tar.gz and Outcomes-a.txt from [PhysioNet 2012](https://physionet.org/content/challenge-2012/1.0.0/). Leave them together in a local directory. Reproduce the three development folds of the joint trajectory classifier with the following command.

~~~bash
CUBLAS_WORKSPACE_CONFIG=:4096:8 python icu/mortality/reproduce.py /path/to/physionet2012
~~~

The reference development result is AP 0.543822 and AUROC 0.873210. The separate set C numbers in the article come from the original test run. The local scorer uses one GPU and one serial request stream.

## Hourly sepsis decisions

The [scorer](sepsis/ensemble.py) combines the two selected programs with their set A calibration parameters. It takes the [PhysioNet 2019](https://physionet.org/content/challenge-2019/1.0.0/) variables in challenge order. For fitting, x is a CUDA float32 tensor of shape (hours, 40), grouped by stay in chronological order. The columns of y are SepsisLabel, the hourly utility gain of alerting, and the zero-based within-stay hour. Prediction uses trailing windows (batch, 48, 40), including the current hour, left padded with NaN. Pass the true within-stay indices to [windows](sepsis/windows.py). The threshold and score scaling are specific to the original set A calibration and training order. This release includes the model components. It does not reconstruct the challenge cohort or tuning run.

## Remaining hospital stay

The [point program](stay/point.py) provides predict(x, y, q) for remaining days. The [distribution program](stay/distribution.py) provides fit(x, y) and predict(q, state) for the 180 daily exceedance probabilities. They take first-48-hour histories in the (records, 41, 48, 5) representation in [the mortality evaluator](mortality/reproduce.py). The last dimension holds the count, mean, minimum, maximum and final measurement for each hour. Unobserved bins have count zero and NaN values. The target is nonnegative remaining hospital days after 48 hours. These are model components for already prepared tensors. The release omits the original patient-level evaluation and calibration data.
