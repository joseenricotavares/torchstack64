"""The network side of the proofs: a network fed the way training fed it, in evaluation mode, on its device,
and two prepared inputs or two outputs compared number by number. The only module of `artifacts` that uses
PyTorch, and only inside its functions, which run only for a bundle whose model is a PyTorch network.
"""

from __future__ import annotations

import contextlib
import math
from collections.abc import Iterator, Mapping
from typing import Any


def network_of(model: Any) -> Any:
    """The module a `torch.compile` wrapper holds, or the module itself."""
    return getattr(model, "_orig_mod", model)


def device_of(network: Any) -> str:
    """Where a network's weights are: the device of its first parameter or buffer, or the CPU."""
    for tensor in _tensors_of(network):
        return str(tensor.device)
    return "cpu"


def _tensors_of(network: Any) -> Iterator[Any]:
    yield from network.parameters()
    yield from network.buffers()


def floating_dtype_of(network: Any) -> Any:
    """The type of a network's floating weights, which its floating inputs are converted to."""
    import torch

    for tensor in _tensors_of(network):
        if tensor.is_floating_point():
            return tensor.dtype
    return torch.get_default_dtype()


def on_device(value: Any, device: str, dtype: Any = None) -> Any:
    """`value` on `device`: tensors moved, NumPy arrays turned into tensors there, and dicts, lists and
    tuples of them followed. With `dtype`, floating tensors take that type (the weights' own), so a
    `float64` array reaches a `float32` network as it would after `.float()`; integer ones (token ids) stay
    as they are."""
    import torch

    if isinstance(value, torch.Tensor):
        moved = value.to(device)
        return moved.to(dtype) if dtype is not None and moved.is_floating_point() else moved
    if type(value).__module__.split(".")[0] == "numpy" and type(value).__name__ == "ndarray":
        return on_device(torch.as_tensor(value), device, dtype)
    if isinstance(value, Mapping):
        return {key: on_device(item, device, dtype) for key, item in value.items()}
    if isinstance(value, tuple) and hasattr(value, "_fields"):  # a named tuple takes its fields one by one
        return type(value)(*(on_device(item, device, dtype) for item in value))
    if isinstance(value, list | tuple):
        return type(value)(on_device(item, device, dtype) for item in value)
    return value


def feed(network: Any, prepared: Any) -> Any:
    """The network's outputs for `prepared`, fed the way `SupervisedTask` feeds a batch: a dict as keyword
    arguments, anything else as one argument; on the network's device, floating inputs in its type, with
    gradients off. Whatever mode the network is in is the caller's."""
    import torch

    moved = on_device(prepared, device_of(network), floating_dtype_of(network))
    with torch.inference_mode():
        return network(**moved) if isinstance(moved, Mapping) else network(moved)


@contextlib.contextmanager
def evaluated(network: Any) -> Iterator[Any]:
    """The network in evaluation mode for the time of the block, and every submodule back in the mode it
    had after it: a save must not change the model it was given."""
    modes = {name: module.training for name, module in network.named_modules()}
    network.eval()
    try:
        yield network
    finally:
        for name, module in network.named_modules():
            module.train(modes.get(name, module.training))


@contextlib.contextmanager
def exact_arithmetic(device: str) -> Iterator[None]:
    """On a GPU, the reduced precision PyTorch may use for float32 matrix products and convolutions (TF32)
    turned off for the time of the block, and back as it was after it, so two runs compare in float32."""
    if not device.startswith("cuda"):
        yield
        return
    import torch

    saved = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    precision = torch.get_float32_matmul_precision()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = saved
        torch.set_float32_matmul_precision(precision)


# -- prepared inputs and outputs ----------------------------------------------------------------------


def as_floats(value: Any) -> Any:
    """A prepared input or an output as a float64 tensor on the CPU, for a comparison; dicts, tuples and
    lists followed. Anything else stays as it is."""
    import torch

    if isinstance(value, torch.Tensor):
        return value.detach().cpu().to(torch.float64)
    if _is_numpy_array(value):
        return torch.as_tensor(value).to(torch.float64)
    if isinstance(value, Mapping):
        return {key: as_floats(item) for key, item in value.items()}
    if isinstance(value, list | tuple) and value and all(_is_tensor(v) or _is_numpy_array(v) for v in value):
        return tuple(as_floats(item) for item in value)
    if isinstance(value, list | tuple):
        try:
            return torch.as_tensor(value, dtype=torch.float64)
        except (TypeError, ValueError, RuntimeError):
            return value
    return value


def largest_difference(
    expected: Any, found: Any, *, atol: float, rtol: float = 0.0, where: str = ""
) -> dict[str, Any] | None:
    """Where two prepared inputs or two outputs differ beyond `atol + rtol * |expected|`: the place, the
    example (the first dimension), the largest difference and both values there; `None` when they agree.
    Shapes and dict keys must match."""
    import torch

    one, other = as_floats(expected), as_floats(found)
    if isinstance(one, Mapping) or isinstance(other, Mapping):
        if not (isinstance(one, Mapping) and isinstance(other, Mapping)):
            return {
                "where": where or "the value",
                "reason": f"a {type(expected).__name__} and a {type(found).__name__}",
            }
        if one.keys() != other.keys():
            return {"where": where or "the dict", "reason": f"the keys {sorted(one)} and {sorted(other)}"}
        for key in one:
            difference = largest_difference(
                one[key], other[key], atol=atol, rtol=rtol, where=f"{where}[{key!r}]"
            )
            if difference is not None:
                return difference
        return None
    if isinstance(one, tuple) or isinstance(other, tuple):
        if not (isinstance(one, tuple) and isinstance(other, tuple)) or len(one) != len(other):
            return {"where": where or "the value", "reason": "a different number of parts"}
        for index, (left, right) in enumerate(zip(one, other, strict=True)):
            difference = largest_difference(left, right, atol=atol, rtol=rtol, where=f"{where}[{index}]")
            if difference is not None:
                return difference
        return None
    if not (isinstance(one, torch.Tensor) and isinstance(other, torch.Tensor)):
        same = one == other
        return None if same is True else {"where": where or "the value", "reason": f"{one!r} and {other!r}"}
    if one.shape != other.shape:
        return {
            "where": where or "the value",
            "reason": f"the shapes {tuple(one.shape)} and {tuple(other.shape)}",
        }
    if one.numel() == 0:
        return None
    nan_one, nan_other = one.isnan(), other.isnan()
    gap = (one.nan_to_num() - other.nan_to_num()).abs()
    gap = torch.where(nan_one ^ nan_other, torch.full_like(gap, math.inf), gap)
    allowed = atol + rtol * one.nan_to_num().abs()
    beyond = gap > allowed
    if not bool(beyond.any()):
        return None
    flat = int(torch.argmax(torch.where(beyond, gap, torch.zeros_like(gap))).item())
    position = list(_unravel(flat, tuple(one.shape)))
    return {
        "where": where,
        "example": position[0] if position else None,
        "position": position[1:],
        "largest": float(gap.max().item()),
        "expected": float(one.reshape(-1)[flat].item()),
        "found": float(other.reshape(-1)[flat].item()),
    }


def _unravel(flat: int, shape: tuple[int, ...]) -> Iterator[int]:
    places = []
    for size in reversed(shape):
        places.append(flat % size)
        flat //= size
    return reversed(places)


def probability_defect(outputs: Any, *, atol: float = 1e-4) -> str | None:
    """Why a network's outputs on the example are not probabilities, or `None` when they look like them.

    - With two columns or more: every row is in [0, 1] and sums to 1, as after a softmax.
    - With one column: every value is in [0, 1], as after a sigmoid. A binary network that answers logits
      gives the negatives values below 0 once it separates the classes; measured on binary networks trained
      to separate them, no 32-row example of their logits was ever all in [0, 1].

    A row sums to 1 only as far as its type holds (`sum_tolerance`).
    """
    import torch

    if not isinstance(outputs, torch.Tensor) or outputs.dim() not in (1, 2) or not len(outputs):
        return "they are not a tensor with a row per input"
    values = outputs.detach().cpu()
    tolerance = sum_tolerance(values.dtype, atol)
    values = values.to(torch.float64)
    if values.dim() == 1:
        values = values.unsqueeze(1)
    outside = ~((values >= 0) & (values <= 1))
    if bool(outside.any()):
        row = int(outside.any(dim=1).nonzero()[0])
        return f"row {row} has values outside [0, 1]: {_shown_row(values[row])}"
    if values.shape[1] > 1:
        sums = values.sum(dim=1)
        off = (sums - 1).abs() > tolerance
        if bool(off.any()):
            row = int(off.nonzero()[0])
            return f"row {row} sums to {float(sums[row]):.4g}, not 1: {_shown_row(values[row])}"
    return None


def sum_tolerance(dtype: Any, atol: float) -> float:
    """How far a row of probabilities in `dtype` may be from summing to 1: `atol`, or the type's epsilon
    when that is larger. After a softmax in half precision the rounded values sum to 1 only that closely
    (about 1e-3 in `float16`, 8e-3 in `bfloat16`)."""
    import torch

    return max(atol, torch.finfo(dtype).eps) if dtype.is_floating_point else atol


def looks_like_probabilities(outputs: Any, *, atol: float = 1e-4) -> bool:
    """Whether a network's outputs on the example already look like probabilities (`probability_defect`)."""
    return probability_defect(outputs, atol=atol) is None


def _shown_row(row: Any, *, most: int = 6) -> str:
    numbers = [f"{value:.4g}" for value in row.tolist()[:most]]
    return "[" + ", ".join(numbers) + (", ...]" if len(row) > most else "]")


def _is_tensor(value: Any) -> bool:
    return (
        type(value).__module__.split(".")[0] == "torch"
        and hasattr(value, "shape")
        and hasattr(value, "dtype")
    )


def _is_numpy_array(value: Any) -> bool:
    return type(value).__module__.split(".")[0] == "numpy" and type(value).__name__ == "ndarray"
