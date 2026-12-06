"""The one place where the library decides which device to compute on.

Every part of the library that places tensors (training, evaluation, prediction, loading a model to
serve) takes a `device` argument whose default is `None`, and `None` means "ask this package". The
answer comes from the first of these that is set:

1. `use_device("cpu")`, a context manager for one block of code (one thread, one task);
2. `set_device("cuda:1")`, the default for the whole process;
3. the environment variable `TORCHSTACK64_DEVICE`, so a notebook can run on the CPU in CI without
   being edited;
4. `"auto"`: the best accelerator this machine has (CUDA, then any other PyTorch accelerator, then
   Apple's MPS), and the CPU when there is none.

Which function answers which question:

- `current_device(device=None)`: the concrete name to use now: `device` itself when given, else the one
  the chain above picks, with `"auto"` replaced by what this machine has.
- `resolve_torch_device(device=None)`: the same, as a `torch.device` that this machine really has.
- `validate_device_name(device)`: checks a name without resolving it, so a config can fail early.

Inside the package, `hardware.best_available()` is what `"auto"` becomes.
"""

from torchstack64.devices.selection import (
    current_device,
    resolve_torch_device,
    set_device,
    use_device,
    validate_device_name,
)

__all__ = [
    "current_device",
    "resolve_torch_device",
    "set_device",
    "use_device",
    "validate_device_name",
]
