"""Does the bundle answer like the model that was trained? The proofs that say so, before the bundle exists
and every time it is loaded.

- `example`: the `Example` a bundle is proved on, drawn from validation data in the four forms the proofs
  compare, and the file the bundle keeps it in, with its answers.
- `answers`: two sets of answers compared, with the rule for a near tie; the same comparison when a
  bundle is saved, when it is loaded, and in a project's tests.
- `modules`: the network side, for a PyTorch model: a network fed the way training fed it, and two
  prepared inputs or two outputs compared number by number. PyTorch is imported inside its functions only.
- `suite`: the proofs in their order, on a bundle written in its staging folder, and the check of the
  example every load makes.

Nothing here knows the predictor classes: the proofs take the trained model and the predictor loaded from
the bundle as objects, so `save_bundle` and the classes can use them without a cycle.
"""

from torchstack64.artifacts.proofs.answers import Difference, answers_of, compare_answers
from torchstack64.artifacts.proofs.example import (
    EXAMPLE_FILE,
    EXAMPLE_SIZE,
    Example,
    as_json,
    example_file,
    read_example_file,
    rows_of,
    take,
)
from torchstack64.artifacts.proofs.modules import (
    device_of,
    evaluated,
    exact_arithmetic,
    feed,
    floating_dtype_of,
    largest_difference,
    looks_like_probabilities,
    network_of,
    on_device,
)
from torchstack64.artifacts.proofs.suite import (
    PREPARED_ATOL,
    PREPARED_RTOL,
    PROOF_ORDER,
    Proved,
    Subject,
    describe_difference,
    examine,
    prove_on_example,
    shown_names,
    target_columns,
)

__all__ = [
    "EXAMPLE_FILE",
    "EXAMPLE_SIZE",
    "PREPARED_ATOL",
    "PREPARED_RTOL",
    "PROOF_ORDER",
    "Difference",
    "Example",
    "Proved",
    "Subject",
    "answers_of",
    "as_json",
    "compare_answers",
    "describe_difference",
    "device_of",
    "evaluated",
    "exact_arithmetic",
    "examine",
    "example_file",
    "feed",
    "floating_dtype_of",
    "largest_difference",
    "looks_like_probabilities",
    "network_of",
    "on_device",
    "prove_on_example",
    "read_example_file",
    "rows_of",
    "shown_names",
    "take",
    "target_columns",
]
