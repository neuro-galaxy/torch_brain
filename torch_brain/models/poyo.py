import inspect
import logging
import warnings
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch_brain.batching import pad8, track_mask8
from torch_brain.data import Data
from torch_brain.datasets import Dataset
from torch_brain.nn import (
    InfiniteVocabEmbedding,
    RotaryCrossAttention,
    RotarySelfAttention,
    RotaryTimeEmbedding,
)

logger = logging.getLogger(__name__)


class POYO(nn.Module):
    """POYO model from `Azabou et al. 2023, A Unified, Scalable Framework for Neural Population Decoding <https://arxiv.org/abs/2310.16046>`_.

    POYO is a transformer-based model for neural decoding from electrophysiological
    recordings.

    1. Input tokens are constructed by combining unit embeddings, token type embeddings,
       and time embeddings for each spike in the sequence.

    2. The input sequence is compressed using cross-attention, where learnable latent
       tokens (each with an associated timestamp) attend to the input tokens.

    3. The compressed latent token representations undergo further refinement through
       multiple self-attention processing layers.

    4. Query tokens are constructed for the desired outputs by combining session
       embeddings, and output timestamps.

    5. These query tokens attend to the processed latent representations through
       cross-attention, producing outputs in the model's dimensional space (dim).

    6. Finally, a task-specific linear layer maps the outputs from the model dimension
       to the appropriate output dimension.

    Use the transform returned by :meth:`get_input_fn` to convert
    :class:`~torch_brain.data.Data` samples into the inputs of :meth:`forward`.
    See its documentation for expected attributes.

    Args:
        sequence_length: Maximum duration of the input spike sequence (in seconds)
        latent_step: Timestep of the latent grid (in seconds)
        num_latents_per_step: Number of unique latent tokens (repeated at every latent step)
        dim: Hidden dimension of the model
        dim_out: Output dimension of the model
        depth: Number of processing layers (self-attentions in the latent space)
        dim_head: Dimension of each attention head
        cross_heads: Number of attention heads used in a cross-attention layer
        self_heads: Number of attention heads used in a self-attention layer
        ffn_dropout: Dropout rate for feed-forward networks
        lin_dropout: Dropout rate for linear layers
        atn_dropout: Dropout rate for attention
        emb_init_scale: Scale for embedding initialization
        t_min: Minimum timestamp resolution for rotary embeddings
        t_max: Maximum timestamp resolution for rotary embeddings
    """

    def __init__(
        self,
        *,
        sequence_length: float,
        latent_step: float,
        num_latents_per_step: int = 64,
        dim_out: int,
        dim: int = 512,
        depth: int = 2,
        dim_head: int = 64,
        cross_heads: int = 1,
        self_heads: int = 8,
        ffn_dropout: float = 0.2,
        lin_dropout: float = 0.4,
        atn_dropout: float = 0.0,
        emb_init_scale: float = 0.02,
        t_min: float = 1e-4,
        t_max: float = 2.0627,
    ):
        super().__init__()

        self._validate_params(sequence_length, latent_step)

        self.sequence_length = sequence_length
        self.latent_step = latent_step
        self.num_latents_per_step = num_latents_per_step

        # embeddings
        self.unit_emb = InfiniteVocabEmbedding(dim, init_scale=emb_init_scale)
        self.session_emb = InfiniteVocabEmbedding(dim, init_scale=emb_init_scale)
        self.token_type_emb = nn.Embedding(4, dim)
        self.latent_emb = nn.Embedding(num_latents_per_step, dim)
        nn.init.normal_(self.token_type_emb.weight, std=emb_init_scale)
        nn.init.normal_(self.latent_emb.weight, std=emb_init_scale)
        self.rotary_emb = RotaryTimeEmbedding(
            head_dim=dim_head,
            rotate_dim=dim_head // 2,
            t_min=t_min,
            t_max=t_max,
        )

        self.dropout = nn.Dropout(p=lin_dropout)

        # encoder layer
        self.enc_atn = RotaryCrossAttention(
            dim=dim,
            heads=cross_heads,
            dropout=atn_dropout,
            dim_head=dim_head,
            rotate_value=True,
        )
        self.enc_ffn = nn.Sequential(
            nn.LayerNorm(dim), FeedForward(dim=dim, dropout=ffn_dropout)
        )

        # process layers
        self.proc_layers = nn.ModuleList([])
        for _ in range(depth):
            self.proc_layers.append(
                nn.Sequential(
                    RotarySelfAttention(
                        dim=dim,
                        heads=self_heads,
                        dropout=atn_dropout,
                        dim_head=dim_head,
                        rotate_value=True,
                    ),
                    nn.Sequential(
                        nn.LayerNorm(dim),
                        FeedForward(dim=dim, dropout=ffn_dropout),
                    ),
                )
            )

        # decoder layer
        self.dec_atn = RotaryCrossAttention(
            dim=dim,
            heads=cross_heads,
            dropout=atn_dropout,
            dim_head=dim_head,
            rotate_value=False,
        )
        self.dec_ffn = nn.Sequential(
            nn.LayerNorm(dim), FeedForward(dim=dim, dropout=ffn_dropout)
        )

        # Output projections + loss
        self.readout = nn.Linear(dim, dim_out)

        self.dim = dim
        # TODO(v0.3): remove when fully deprecating `tokenize` method
        self._tokenize_fn: POYOInputFn | None = None

    def forward(
        self,
        *,
        # input sequence
        input_unit_index: torch.Tensor,
        input_timestamps: torch.Tensor,
        input_token_type: torch.Tensor,
        input_mask: torch.Tensor | None = None,
        # latent sequence
        latent_index: torch.Tensor,
        latent_timestamps: torch.Tensor,
        # Metadata for queries
        session_index: torch.Tensor,
        # output sequence
        output_timestamps: torch.Tensor,
        output_mask: torch.Tensor | None = None,
        unpack_output: bool = False,
    ) -> torch.Tensor | list[torch.Tensor]:
        """Forward pass of the POYO model.

        The model processes input spike sequences through its encoder-processor-decoder
        architecture to generate task-specific predictions.

        Args:
            input_unit_index: Unit indices of shape :math:`(B, N_{in})`.
            input_timestamps: Spike timestamps of shape :math:`(B, N_{in})`.
            input_token_type: Token type indices of shape :math:`(B, N_{in})`.
            input_mask: Boolean mask of shape :math:`(B, N_{in})`.
            latent_index: Latent token indices of shape :math:`(B, N_{lat})`.
            latent_timestamps: Latent token timestamps of shape :math:`(B, N_{lat})`.
            session_index: Session indices of shape :math:`(B,)`.
            output_timestamps: Output query timestamps of shape :math:`(B, N_{out})`.
            output_mask: Boolean mask of shape :math:`(B, N_{out})`.
                Required when ``unpack_output=True``.
            unpack_output: If ``False``, returns a padded tensor of shape
                :math:`(B, N_{out}, D_{out})`; use ``output_mask`` to index valid entries.
                If ``True``, returns a list of :math:`B` tensors each of shape
                :math:`(N_{out,i}, D_{out})` containing only the valid outputs.

        Returns:
            Shape :math:`(B, N_{out}, D_{out})` when ``unpack_output=False``,
            or a list of :math:`B` tensors of shape :math:`(N_{out,i}, D_{out})`
            when ``unpack_output=True``.
        """

        if self.unit_emb.is_lazy():
            raise ValueError(
                "Unit vocabulary has not been initialized, please use "
                "`model.unit_emb.initialize_vocab(unit_ids)`"
            )

        if self.session_emb.is_lazy():
            raise ValueError(
                "Session vocabulary has not been initialized, please use "
                "`model.session_emb.initialize_vocab(session_ids)`"
            )

        # input
        inputs = self.unit_emb(input_unit_index) + self.token_type_emb(input_token_type)
        input_timestamp_emb = self.rotary_emb(input_timestamps)

        # latents
        latents = self.latent_emb(latent_index)
        latent_timestamp_emb = self.rotary_emb(latent_timestamps)

        # outputs
        output_queries = self.session_emb(session_index).unsqueeze(1)
        output_queries = output_queries.expand(-1, output_timestamps.size(1), -1)
        output_timestamp_emb = self.rotary_emb(output_timestamps)

        # encode
        latents = latents + self.enc_atn(
            latents,
            inputs,
            latent_timestamp_emb,
            input_timestamp_emb,
            input_mask,
        )
        latents = latents + self.enc_ffn(latents)

        # process
        for self_attn, self_ff in self.proc_layers:
            latents = latents + self.dropout(self_attn(latents, latent_timestamp_emb))
            latents = latents + self.dropout(self_ff(latents))

        # decode
        output_queries = output_queries + self.dec_atn(
            output_queries,
            latents,
            output_timestamp_emb,
            latent_timestamp_emb,
        )
        output_latents = output_queries + self.dec_ffn(output_queries)
        output = self.readout(output_latents)

        if unpack_output and output_mask is None:
            raise ValueError("output_mask is required when unpack_output=True")

        if unpack_output:
            output = [output[b][output_mask[b]] for b in range(output.size(0))]

        return output

    def get_input_fn(self) -> "POYOInputFn":
        r"""Returns the transform that converts a :class:`~torch_brain.data.Data`
        sample into POYO inputs.

        The transform builds the input spike tokens (with a start and end token for
        every unit), the latent tokens, and the session index. It is intended to be
        used as the last transform of a :class:`~torch_brain.datasets.Dataset`, with
        batches assembled by :func:`~torch_brain.batching.collate`.

        The returned transform holds a copy of the unit and session vocabularies, so
        it must be created after they are initialized (e.g. with :meth:`init_vocabs`
        or :meth:`load_pretrained`).

        Expected attributes of ``data``:

        - ``spikes.timestamps``: Spike times in seconds, relative to the start of the
          window (as produced by :meth:`Data.slice <torch_brain.data.Data.slice>`).
        - ``spikes.unit_index``: Index of each spike's unit in ``units``.
        - ``units.id``: Unit identifiers, all present in the unit vocabulary.
        - ``session.id``: Session identifier, present in the session vocabulary.

        Returns:
            A transform that returns a dict with all inputs to :meth:`forward`,
            except ``output_timestamps`` and ``output_mask``.
        """
        if self.unit_emb.is_lazy() or self.session_emb.is_lazy():
            raise ValueError(
                "Unit and session vocabularies must be initialized before calling "
                "`get_input_fn()`. Use `model.init_vocabs(dataset)`."
            )
        return POYOInputFn(
            sequence_length=self.sequence_length,
            latent_step=self.latent_step,
            num_latents_per_step=self.num_latents_per_step,
            unit_vocab=dict(self.unit_emb.vocab),
            session_vocab=dict(self.session_emb.vocab),
        )

    # TODO(v0.3): remove when fully deprecating `tokenize` method
    def tokenize(self, data: Data) -> dict:
        r"""Converts a :class:`~torch_brain.data.Data` sample into POYO inputs.

        Prefer :meth:`get_input_fn`, which does not drag the model into
        ``DataLoader`` workers.
        """
        fn = self._tokenize_fn
        if fn is None:
            warnings.warn(
                "`POYO.tokenize` is soft deprecated and will be removed in a future "
                "version of torch_brain. Please switch to `POYO.get_input_fn()`.",
                stacklevel=2,
            )
        if (
            fn is None
            or fn.unit_vocab is not self.unit_emb.vocab
            or fn.session_vocab is not self.session_emb.vocab
        ):
            fn = self.get_input_fn()
            # Track the live vocabs, so that in-place vocab edits are reflected
            fn.unit_vocab = self.unit_emb.vocab
            fn.session_vocab = self.session_emb.vocab
            self._tokenize_fn = fn
        return fn(data)

    def _validate_params(self, sequence_length, latent_step):
        r"""Ensure: sequence_length, and latent_step are floating point numbers greater
        than zero. And sequence_length is a multiple of latent_step.
        """

        if not isinstance(sequence_length, float):
            raise ValueError("sequence_length must be a float")
        if not sequence_length > 0:
            raise ValueError("sequence_length must be greater than 0")
        self.sequence_length = sequence_length

        if not isinstance(latent_step, float):
            raise ValueError("latent_step must be a float")
        if not latent_step > 0:
            raise ValueError("latent_step must be greater than 0")
        self.latent_step = latent_step

        # check if sequence_length is a multiple of latent_step
        if abs(sequence_length % latent_step) > 1e-10:
            logger.warning(
                f"sequence_length ({sequence_length}) is not a multiple of latent_step "
                f"({latent_step}). This is a simple warning, and this behavior is allowed."
            )

    def init_vocabs(self, dataset: Dataset):
        """Initializes model's unit_emb and session_emb vocabularies.

        Args:
            dataset: A :class:`Dataset` with :class:`SpikingDatasetMixin`.
        """
        if hasattr(dataset, "get_unit_ids") and inspect.ismethod(dataset.get_unit_ids):
            unit_ids = dataset.get_unit_ids()
        else:
            raise ValueError(
                "Could not call method ``get_unit_ids()`` on input ``dataset``."
                " Perhaps this is not a spiking dataset?"
                " Consider adding ``SpikingDatasetMixin`` to your Dataset class, which would"
                " provide this method."
            )
        self.unit_emb.initialize_vocab(unit_ids)
        self.session_emb.initialize_vocab(dataset.recording_ids)

    @classmethod
    def load_pretrained(cls, checkpoint_path: str | Path) -> "POYO":
        """Load a pretrained POYO model from a checkpoint file.

        Args:
            checkpoint_path: Path to the checkpoint file containing model weights and hyperparameters.

        Returns:
            An instance of the POYO model with weights loaded from the checkpoint.
        """
        # For now, we are loading from the checkpoint generated using the official
        # Lightning trainer
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        hparams = ckpt["hyper_parameters"]["model"]
        hparams.pop("_target_", None)
        state_dict = {k.replace("model.", ""): v for k, v in ckpt["state_dict"].items()}

        # Infer `dim_out` from shape of readout weights
        dim_out = state_dict["readout.weight"].size(0)

        model = cls(**hparams, dim_out=dim_out)
        model.load_state_dict(state_dict)
        return model


@dataclass
class POYOInputFn:
    r"""Transform returned by :meth:`POYO.get_input_fn`."""

    sequence_length: float
    latent_step: float
    num_latents_per_step: int
    unit_vocab: dict[str, int]
    session_vocab: dict[str, int]

    def __call__(self, data: Data) -> dict:
        # context window
        start, end = 0, self.sequence_length

        ### prepare input
        unit_ids = data.units.id
        spike_unit_index = data.spikes.unit_index
        spike_timestamps = data.spikes.timestamps

        # create start and end tokens for each unit
        (
            se_token_type_index,
            se_unit_index,
            se_timestamps,
        ) = create_start_end_unit_tokens(unit_ids, start, end)

        # append start and end tokens to the spike sequence
        spike_token_type_index = np.concatenate(
            [se_token_type_index, np.zeros_like(spike_unit_index)]
        )
        spike_unit_index = np.concatenate([se_unit_index, spike_unit_index])
        spike_timestamps = np.concatenate([se_timestamps, spike_timestamps])

        # unit_index is relative to the recording, so we want it to map it to
        # the global unit index
        local_to_global_map = np.array([self.unit_vocab[uid] for uid in unit_ids])
        spike_unit_index = local_to_global_map[spike_unit_index]

        ### prepare latents
        latent_index, latent_timestamps = create_linspace_latent_tokens(
            start,
            end,
            step=self.latent_step,
            num_latents_per_step=self.num_latents_per_step,
        )

        # create session index for output
        session_index = self.session_vocab[data.session.id]

        return dict(
            # input sequence (keys/values for the encoder)
            input_unit_index=pad8(spike_unit_index),
            input_timestamps=pad8(spike_timestamps),
            input_token_type=pad8(spike_token_type_index),
            input_mask=track_mask8(spike_unit_index),
            # latent sequence
            latent_index=latent_index,
            latent_timestamps=latent_timestamps,
            # metadata needed for decoder queries
            session_index=session_index,
        )


class _GEGLU(nn.Module):
    """Gated Gaussian Error Linear Unit (GEGLU) activation function, as introduced in
    the paper "GLU Variants Improve Transformer" (https://arxiv.org/abs/2002.05202).
    """

    def forward(self, x):
        x, gates = x.chunk(2, dim=-1)
        return x * F.gelu(gates)


class FeedForward(nn.Module):
    """A feed-forward network with GEGLU activation.

    Args:
        dim: Input and output dimension
        mult: Multiplier for hidden dimension. Defaults to 4
        dropout: Dropout probability. Defaults to 0.2
    """

    def __init__(self, dim: int, mult: int = 4, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim * mult * 2),
            _GEGLU(),
            nn.Dropout(p=dropout),
            nn.Linear(dim * mult, dim),
        )

    def forward(self, x):
        return self.net(x)


class TokenType(Enum):
    DEFAULT = 0
    START_OF_SEQUENCE = 1
    END_OF_SEQUENCE = 2


def create_start_end_unit_tokens(unit_ids: np.ndarray, start: float, end: float):
    r"""Creates for each unit a start and end token. Each token is defined by the
    unit index, the token type index and the timestamps.

    Args:
        unit_ids: List of unit identifiers.
        start: The start time of the sequence.
        end: The end time of the sequence.
    """
    U = len(unit_ids)

    token_type_index = np.array(
        [TokenType.START_OF_SEQUENCE.value, TokenType.END_OF_SEQUENCE.value],
        dtype=np.int64,
    )
    token_type_index = np.tile(token_type_index, U)  # (2,) -> (U*2,)

    unit_index = np.arange(U)
    unit_index = np.repeat(unit_index, 2)  # (U,) -> (U*2,)

    timestamps = np.array([start, end], dtype=np.float64)
    timestamps = np.tile(timestamps, U)  # (2,) -> (U*2,)
    return token_type_index, unit_index, timestamps


def create_linspace_latent_tokens(
    start: float, end: float, step: float, num_latents_per_step: int
):
    r"""Creates a sequence of latent tokens. Each token is defined by the
    latent index and the timestamps. The sequence is defined by the start and end
    time and the step size. The group of `num_latents_per_step` latents is repeated
    for each step.

    Args:
        start: The start time of the sequence.
        end: The end time of the sequence.
        step: The step size.
        num_latents_per_step: The number of latents per step.
    """
    sequence_len = end - start
    latent_timestamps = np.arange(0, sequence_len, step) + step / 2 + start
    latent_index = np.arange(num_latents_per_step, dtype=np.int64)

    T = len(latent_timestamps)
    U = len(latent_index)

    latent_timestamps = np.repeat(latent_timestamps, U)  # (T,) -> (T*U,)
    latent_index = np.tile(latent_index, T)  # (U,) -> (T*U,)
    return latent_index, latent_timestamps
