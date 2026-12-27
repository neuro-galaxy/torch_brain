from dataclasses import dataclass

import numpy as np
import torch.nn as nn
from torch import Tensor
from torch.nn.utils import parametrize

from torch_brain.data import Data


class EEGNet(nn.Module):
    r"""EEGNet from `Lawhern et al. 2018, EEGNet: a compact convolutional neural network
    for EEG-based brain-computer interfaces <https://doi.org/10.1088/1741-2552/aace8c>`_.

    EEGNet classifies a window of multi-channel EEG in three steps:

    1. A temporal convolution learns :math:`F_1` frequency filters.
    2. A depthwise convolution over all channels learns :math:`D` spatial filters for
       each frequency filter.
    3. A separable convolution summarizes each of the :math:`D \cdot F_1` feature
       maps over time, and mixes them into :math:`F_2` features.

    A linear layer then maps the flattened features to class logits. This follows the
    authors' reference implementation (`arl-eegmodels
    <https://github.com/vlawhern/arl-eegmodels>`_), including the max-norm constraints
    on the spatial filters and on the classifier. The defaults give EEGNet-8,2.

    Use the transform returned by :meth:`get_input_fn` to convert
    :class:`~torch_brain.data.Data` samples into the input of :meth:`forward`.

    Args:
        num_channels: Number of input channels :math:`C`.
        num_samples: Number of time samples :math:`T` in an input window.
        num_classes: Number of output classes.
        num_temporal_filters: Number of temporal filters :math:`F_1`. Defaults to ``8``.
        depth_multiplier: Number of spatial filters per temporal filter :math:`D`.
            Defaults to ``2``.
        num_pointwise_filters: Number of pointwise filters :math:`F_2`. Defaults to
            :math:`D \cdot F_1`.
        kernel_length: Length of the temporal filters (in samples). The paper uses
            half the sampling rate. Defaults to ``64``.
        dropout: Dropout rate. The paper uses ``0.5`` for within-subject and ``0.25``
            for cross-subject classification. Defaults to ``0.5``.
        max_norm: Maximum L2 norm of each class's weights in the classifier.
            Defaults to ``0.25``.
    """

    def __init__(
        self,
        num_channels: int,
        num_samples: int,
        num_classes: int,
        num_temporal_filters: int = 8,
        depth_multiplier: int = 2,
        num_pointwise_filters: int | None = None,
        kernel_length: int = 64,
        dropout: float = 0.5,
        max_norm: float = 0.25,
    ):
        super().__init__()
        self.num_channels = num_channels
        self.num_samples = num_samples

        f1 = num_temporal_filters
        d_f1 = depth_multiplier * f1
        f2 = num_pointwise_filters or d_f1

        spatial = nn.Conv2d(f1, d_f1, (num_channels, 1), groups=f1, bias=False)
        parametrize.register_parametrization(spatial, "weight", _MaxNorm(1.0))
        self.features = nn.Sequential(
            _SamePad(kernel_length),
            nn.Conv2d(1, f1, (1, kernel_length), bias=False),
            _BatchNorm(f1),
            spatial,
            _BatchNorm(d_f1),
            nn.ELU(),
            nn.AvgPool2d((1, 4)),
            nn.Dropout(dropout),
            _SamePad(16),
            nn.Conv2d(d_f1, d_f1, (1, 16), groups=d_f1, bias=False),
            nn.Conv2d(d_f1, f2, 1, bias=False),
            _BatchNorm(f2),
            nn.ELU(),
            nn.AvgPool2d((1, 8)),
            nn.Dropout(dropout),
            nn.Flatten(),
        )
        self.classifier = nn.Linear(f2 * (num_samples // 32), num_classes)
        parametrize.register_parametrization(
            self.classifier, "weight", _MaxNorm(max_norm)
        )

    def forward(self, x: Tensor) -> Tensor:
        r"""
        Args:
            x: EEG windows of shape :math:`(B, C, T)`.

        Returns:
            Class logits of shape :math:`(B, N)`.

        Shape legend:
            - :math:`B`: Batch size
            - :math:`C`: Number of channels (``num_channels``)
            - :math:`T`: Number of time samples (``num_samples``)
            - :math:`N`: Number of classes (``num_classes``)
        """
        return self.classifier(self.features(x.unsqueeze(1)))

    def get_input_fn(self) -> "EEGNetInputFn":
        r"""Returns the transform that converts a :class:`~torch_brain.data.Data`
        sample into the input of :meth:`forward`.

        It is intended to be used as the last transform of a
        :class:`~torch_brain.datasets.Dataset`, with batches assembled by
        :func:`~torch_brain.batching.collate`. Resampling, filtering and scaling of
        the signal are left to earlier transforms.

        Expected attributes of ``data``:

        - ``eeg.signal``: Signal of shape :math:`(T, C)`.

        The transform returns a dict with ``x``, a ``float32`` array of shape
        :math:`(C, T)`. It raises ``ValueError`` if the shape is not
        ``(num_channels, num_samples)``.
        """
        return EEGNetInputFn(self.num_channels, self.num_samples)


@dataclass
class EEGNetInputFn:
    r"""Transform returned by :meth:`EEGNet.get_input_fn`."""

    num_channels: int
    num_samples: int

    def __call__(self, data: Data) -> dict:
        x = np.asarray(data.eeg.signal, dtype=np.float32).T
        if x.shape != (self.num_channels, self.num_samples):
            raise ValueError(
                f"Expected an input of shape {(self.num_channels, self.num_samples)} "
                f"(channels, samples), got {x.shape}."
            )
        return {"x": np.ascontiguousarray(x)}


class _SamePad(nn.ZeroPad2d):
    # Keras "same" padding, without torch's warning for even kernels
    def __init__(self, kernel_length: int):
        super().__init__(((kernel_length - 1) // 2, kernel_length // 2, 0, 0))


class _BatchNorm(nn.BatchNorm2d):
    # Keras defaults, as in the reference implementation
    def __init__(self, num_features: int):
        super().__init__(num_features, eps=1e-3, momentum=0.01)


class _MaxNorm(nn.Module):
    def __init__(self, max_norm: float):
        super().__init__()
        self.max_norm = max_norm

    def forward(self, weight: Tensor) -> Tensor:
        return weight.renorm(2, 0, self.max_norm)
