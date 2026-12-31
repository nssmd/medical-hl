# Reproducing the reported results

Run commands from the repository root. The reference environment used Linux, an RTX A6000, Python 3.12, PyTorch 2.15.0 with CUDA 13.2, and NumPy 2.6.0. The classifier uses GPU tensor operations. Hardware and library differences may change decisions near a tie.

## Public archives

Obtain the named zip files from the [Time Series Classification archive](https://www.timeseriesclassification.com/) under the original terms. Retain the original compressed files. Names and SHA-256 digests are in [archives.json](../benchmarks/archives.json). The data directory should contain ECG200.zip, ECG5000.zip and the other archives named in the manifest. The multivariate loader uses the multichannel .ts files and the single-channel loader uses the original .txt files. The evaluator checks file integrity before loading arrays.

~~~bash
python -m benchmarks.replay --data data
~~~

The original 18 test sets contain 13,580 records. The reference macro accuracy is 82.282181%. To replay the ECG splits, also obtain [the Java index archive](https://drive.google.com/file/d/1FsG7Fp74y_TpaPhJ7U066ot8A07BPhr3/view) linked from the [Bake Off Redux procedure](https://tsml-eval.readthedocs.io/en/stable/publications/2023/tsc_bakeoff/tsc_bakeoff_2023.html) and save it as data/splits.zip. The expected digest is in [ecg.json](../benchmarks/ecg.json).

~~~bash
python -m benchmarks.replay --data data --suite ecg --split 0
python -m benchmarks.replay --data data --suite ecg
python -m benchmarks.overlap --data data
~~~

The ECG reference mean is 96.475228%. To distribute fits across four GPUs, run four commands with --shards 4 and a distinct --shard from 0 to 3. Set CUDA_VISIBLE_DEVICES to the assigned GPU for each. Aggregate individual fit results across shards. Shards may have different sizes.

### Training order

The binary multichannel procedure constructs folds in original TRAIN order. A group consists of records whose float32 signals are byte-identical. Three stratified 3-fold rounds use seeds 413, 827 and 1201. Each of 12 programs supplies out-of-fold margins. The selector standardizes and clips them, evaluates 210 singleton and pair rules over 2,048 weighted draws, and keeps up to four programs. The same training set is shuffled for the final refit using NumPy seed 719. Candidate fits use PyTorch seed 8021. Batched query permutations use seed 413. Test scores and the reference weights are consulted only for verification after fitting. Moving the final shuffle before the inner fitting step can change randomized features and model weights.

Seven ECG tasks use the single-channel route. The separate small-sample branch is for long series with very few training examples. Multiclass multichannel tasks use the fixed kernel program. Accuracy is computed per dataset. The 30 split scores are averaged within each ECG dataset before pooling across datasets. Split zero is the original split. The overlap audit uses row indices and exact waveform equality. It cannot establish subject independence without subject IDs.

## Numerical checks and sources

~~~bash
python verify.py
python -m benchmarks.secondary
python -m benchmarks.contrast
~~~

The original score matrix [All-18.csv](../results/All-18.csv) is in percent. [public-39.csv](../results/public-39.csv) uses proportions. [audit.csv](../results/audit.csv) holds the original ECG counts and timings. [reproduction.json](../results/reproduction.json) describes the release checks. Reference times exclude program search.

The ECG analysis uses [published results files](../results/sources.csv) for 35 comparators. The other three methods have only dataset means from the [MASHT results](https://github.com/joschac/masht). Use the published InceptionT, ResNet, Hydra-MR and Multi-R test-fold CSV files with filenames InceptionT.csv, ResNet.csv, Hydra-MR.csv and Multi-R.csv to reproduce the ten-dataset comparison.

~~~bash
python -m benchmarks.univariate --data reference_csv_dir
~~~

The descriptive paired ECG intervals enumerate all 7^7 ordered bootstrap samples of the seven dataset differences. Each difference uses the mean over the 30 splits. Related recordings and datasets limit the interpretation. The intervals do not adjust for earlier use of benchmark feedback.

The supplementary tables are frozen measurements. The release does not include third-party baseline training environments, the language-model search infrastructure, or every development revision.

## Reading the transfer and EEG results

The [transfer table](../results/All-transfer.csv) contains 40 methods. Compare four-task means using the 30 rows with an observation for every task. The other ten rows are missing BasicMotions. Each task has equal weight. HL averages 89.30% and ROCKET averages 85.37%.

The [BCI Competition IV 2b file](../results/R25-bci.csv) preserves the historical run names. The paper uses the following mapping.

| CSV model | Method | Participant mean | Correct trials |
|---|---|---:|---:|
| R23 | Frozen HL classifier | 85.56% | 2,437 of 2,840 |
| HL | Prespecified spectral rule | 79.49% | 2,265 of 2,840 |
| R20 | Earlier shared program | 85.71% | 2,441 of 2,840 |

The accuracy column averages the nine participant accuracies with equal weight. The count column pools trials across participants. These summaries weight participants differently.
