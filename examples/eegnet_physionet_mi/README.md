# EEGNet on PhysioNet-MI

This example trains [EEGNet](https://doi.org/10.1088/1741-2552/aace8c) to classify which
movement a subject is imagining (left fist, right fist, both fists, or both feet) from 4
seconds of EEG. The model is tested on subjects that it has never seen.

We use the [PhysioNet-MI](https://physionet.org/content/eegmmidb/1.0.0/) dataset with the
splits from [CBraMod](https://arxiv.org/abs/2412.07236), so the results can be compared with
other papers.

This example shows how to:

1. Get the train, valid and test splits from `PhysioNetMI2009`.
2. Preprocess EEG in a transform.
3. Sample fixed-length windows around trials with `TrialSampler`.

## Running the example

1. Install some packages:
```bash
pip install torch scipy scikit-learn tqdm
```

2. Download and preprocess the dataset (3.4GB download, and 6.7GB of disk after processing):
```bash
brainsets prepare physionet_mi_2009 --raw-dir data/raw --processed-dir data/processed
```

3. Train! (takes ~1.5 minutes on an RTX 5090)
```bash
python train.py --data-root data/processed

# To see other configuration options
python train.py --help
```

## Results

On the test subjects (chance is 25%):

| | Balanced accuracy | Cohen's kappa |
|---|---|---|
| This example (5 seeds) | 61.7 ± 0.3% | 0.489 ± 0.004 |
| EEGNet, reported in CBraMod | 58.1 ± 1.3% | 0.447 ± 0.020 |

**Note:** The preprocessing is not the same. We resample to 128 Hz and z-score each channel,
while CBraMod resamples to 200 Hz and applies high-pass and notch filters. They don't
describe the training setup of their EEGNet baseline.
