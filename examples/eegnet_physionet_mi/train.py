from argparse import ArgumentDefaultsHelpFormatter, ArgumentParser

import numpy as np
import torch
from scipy.signal import resample
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from torch_brain.batching import collate
from torch_brain.data import Data, Interval, RegularTimeSeries
from torch_brain.datasets import PhysioNetMI2009
from torch_brain.models import EEGNet
from torch_brain.samplers import TrialSampler

parser = ArgumentParser(formatter_class=ArgumentDefaultsHelpFormatter)
parser.add_argument("--data-root", default="data/processed", help="Root data directory")
parser.add_argument("--epochs", default=30, type=int, help="Number of epochs")
parser.add_argument("--batch-size", default=64, type=int, help="Batch size")
parser.add_argument("--lr", default=1e-3, type=float, help="Learning rate")
parser.add_argument("--dropout", default=0.25, type=float, help="Dropout rate")
parser.add_argument("--num-workers", default=8, type=int, help="Dataloader workers")
parser.add_argument("--seed", default=0, type=int, help="Random seed")
args = parser.parse_args()

WINDOW_LENGTH = 4.0  # in seconds, starting from the cue
SAMPLING_RATE = 128  # in Hz, same as in the EEGNet paper
NUM_SAMPLES = int(WINDOW_LENGTH * SAMPLING_RATE)
MOVEMENTS = ["left_fist", "right_fist", "both_fists", "both_feet"]


# A transform converts one time-slice of a recording into model inputs and targets.
class Transform:
    def __init__(self, model: EEGNet):
        self.input_fn = model.get_input_fn()

    def __call__(self, data: Data) -> dict:
        x = data.eeg.signal  # shape: (time, channels)
        x = x - x.mean(axis=1, keepdims=True)  # re-reference to the channel average
        # A few recordings are at 128 Hz, and the rest are at 160 Hz
        x = resample(x, NUM_SAMPLES, axis=0)
        x = (x - x.mean(axis=0)) / x.std(axis=0)
        data.eeg = RegularTimeSeries(signal=x, sampling_rate=SAMPLING_RATE)

        # The window starts with the trial, so the first trial in it is the one we want
        target = MOVEMENTS.index(data.trials.movement[0])
        return {"model_inputs": self.input_fn(data), "target": np.int64(target)}


def get_dataloader(split: str, model: EEGNet) -> DataLoader:
    dataset = PhysioNetMI2009(args.data_root, split=split, transform=Transform(model))
    windows = {
        recording_id: Interval(trials.start, trials.start + WINDOW_LENGTH)
        for recording_id, trials in dataset.get_sampling_intervals().items()
    }
    sampler = TrialSampler(sampling_intervals=windows, shuffle=split == "train")
    return DataLoader(
        dataset,
        sampler=sampler,
        batch_size=args.batch_size,
        collate_fn=collate,
        num_workers=args.num_workers,
        persistent_workers=args.num_workers > 0,
    )


@torch.no_grad()
def evaluate(model: EEGNet, loader: DataLoader) -> tuple[float, float]:
    model.eval()
    preds, targets = [], []
    for batch in loader:
        logits = model(batch["model_inputs"]["x"].to(device))
        preds.append(logits.argmax(dim=1).cpu())
        targets.append(batch["target"])
    pred, target = torch.cat(preds), torch.cat(targets)
    return balanced_accuracy_score(target, pred), cohen_kappa_score(target, pred)


torch.manual_seed(args.seed)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = EEGNet(
    num_channels=64,
    num_samples=NUM_SAMPLES,
    num_classes=len(MOVEMENTS),
    kernel_length=SAMPLING_RATE // 2,
    dropout=args.dropout,
).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

train_loader = get_dataloader("train", model)
valid_loader = get_dataloader("valid", model)
test_loader = get_dataloader("test", model)

best_accuracy, best_weights = 0.0, None
for epoch in range(args.epochs):
    model.train()
    for batch in tqdm(train_loader, desc=f"Epoch {epoch}", leave=False):
        logits = model(batch["model_inputs"]["x"].to(device))
        loss = nn.functional.cross_entropy(logits, batch["target"].to(device))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    accuracy, kappa = evaluate(model, valid_loader)
    print(f"Epoch {epoch}: valid balanced accuracy {accuracy:.3f}, kappa {kappa:.3f}")
    if accuracy > best_accuracy:
        best_accuracy = accuracy
        best_weights = {k: v.clone() for k, v in model.state_dict().items()}

# The test subjects are only used once, with the best epoch on the valid subjects
model.load_state_dict(best_weights)
accuracy, kappa = evaluate(model, test_loader)
print(f"Test balanced accuracy {accuracy:.3f}, kappa {kappa:.3f}")
