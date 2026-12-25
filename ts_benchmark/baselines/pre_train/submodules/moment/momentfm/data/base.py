from dataclasses import dataclass
from typing import List, Optional, Tuple, Union
import numpy.typing as npt
import torch


@dataclass
class TimeseriesOutputs:
    forecast: npt.NDArray = None
    anomaly_scores: npt.NDArray = None
    logits: npt.NDArray = None
    labels: int = None
    input_mask: npt.NDArray = None
    pretrain_mask: npt.NDArray = None
    reconstruction: npt.NDArray = None
    embeddings: npt.NDArray = None
    metadata: dict = None
    illegal_output: bool = False
    attentions: Optional[torch.Tensor] = None
    hidden_states: Optional[torch.Tensor] = None
