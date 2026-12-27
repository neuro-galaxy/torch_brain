from .eegnet import EEGNet
from .nuclr import NuCLR
from .poyo import POYO

__all__ = ["EEGNet", "NuCLR", "POYO"]

# see docs/source/api_reference.py
__api_ref__ = {
    "description": None,
    "sections": [
        {
            "autosummary": __all__,
        }
    ],
}
