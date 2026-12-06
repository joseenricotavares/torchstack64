# ruff: noqa: E402

from torchstack64.core import require

require("torch", extra="training", purpose="torchstack64.data")

from torchstack64.data.base import PreparedData
from torchstack64.data.labeled import LabeledData

__all__ = ["LabeledData", "PreparedData"]
