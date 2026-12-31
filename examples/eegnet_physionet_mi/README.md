# EEGNet on PhysioNet-MI

This example trains [EEGNet](https://doi.org/10.1088/1741-2552/aace8c) to predict
which movement a subject is imagining from 4 seconds of EEG. The four movements
are left fist, right fist, both fists and both feet.

We use [PhysioNet-MI](https://physionet.org/content/eegmmidb/1.0.0/) with the
subject splits from [CBraMod](https://arxiv.org/abs/2412.07236). We train on
subjects 1-70, select the best epoch on subjects 71-89 and test on subjects
90-109.

The example shows how to load a split with `PhysioNetMI2009`, sample the first
4 seconds of each imagined movement trial with `TrialSampler` and preprocess
the EEG in a transform.

## Running the example

1. Install the dependencies.

   ```bash
   pip install torch scipy scikit-learn tqdm
   ```

2. Download and prepare the dataset (3.4 GB raw, 6.7 GB processed).

   ```bash
   brainsets prepare physionet_mi_2009 --raw-dir data/raw --processed-dir data/processed
   ```

3. Train! This takes ~1.5 minutes on an RTX 5090.

   ```bash
   python train.py --data-root data/processed
   ```

   Run `python train.py --help` to see the other training options.

## Results

On the test subjects (chance is 25%):

| | Balanced accuracy | Cohen's kappa |
|---|---|---|
| This example (5 seeds) | 61.7 ± 0.3% | 0.489 ± 0.004 |
| EEGNet, reported in CBraMod | 58.1 ± 1.3% | 0.447 ± 0.020 |

**Note:** The preprocessing is not the same. Both re-reference the EEG to the channel
average, but we resample to 128 Hz and z-score each channel within each window, while
CBraMod resamples to 200 Hz and applies high-pass and notch filters. The authors do not
describe how they trained their EEGNet baseline.
