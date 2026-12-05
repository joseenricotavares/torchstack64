"""The project's own code inside a bundle: copied when the bundle is written, imported when it is served.

A bundle keeps objects (a trained network, a preparation) and, sometimes, a predictor class of the project's
own; reading them back needs the code they are made of. That code travels inside the bundle, so a service
needs only the bundle and the packages the manifest's `requires` names. Reading and verifying a bundle never
runs that code. Importing it, and reading the objects, does, so the loader does both only when asked to
(`load_trusted_predictor`, or `trust_code=True` on a class), and only after every file matched its checksum.

- `copy`: the write side, in the training process: what is copied, under which name, what is refused.
- `inspection`: read without running anything, on both sides: what the code imports, where each module
  comes from, which distributions install it, whether a module in memory still matches its file, and
  which code a predictor class needs.
- `notebook`: classes and functions defined in notebook cells, written back as a module the bundle carries.
- `objects`: objects kept as they are, the network and the preparation: the code they name, found by
  writing them, the network's structure apart from its tensors, and both read back.
- `importing`: the read side, in the service: making the bundle's code importable, importing the
  predictor, and refusing the modules it conflicts with.
"""

from torchstack64.artifacts.code.copy import (
    BYTECODE_FOLDER,
    CODE_ROOT,
    LIBRARY,
    BundleCode,
    check_predictor,
    code_names,
    skipped,
    write_code,
)
from torchstack64.artifacts.code.importing import import_bundle_code, import_predictor_factory
from torchstack64.artifacts.code.inspection import (
    Distributions,
    Origin,
    code_for_class,
    code_requirements,
    distributions,
    edited_after_import,
    imports_in_source,
    interpreter_folders,
    local_modules,
    module_location,
    origin,
    project_package,
    python_files,
    report_code,
    requirements,
    top_level_imports,
)
from torchstack64.artifacts.code.notebook import export_module, free_names, module_name_for
from torchstack64.artifacts.code.objects import (
    ALIASES_KEY,
    NOTEBOOK_PREFIX,
    NetworkTensors,
    ObjectCode,
    code_for_objects,
    place_tensors,
    read_network,
    read_object,
    references,
    tensors_set_aside,
)

__all__ = [
    "ALIASES_KEY",
    "BYTECODE_FOLDER",
    "CODE_ROOT",
    "LIBRARY",
    "NOTEBOOK_PREFIX",
    "BundleCode",
    "Distributions",
    "NetworkTensors",
    "ObjectCode",
    "Origin",
    "check_predictor",
    "code_for_class",
    "code_for_objects",
    "code_names",
    "code_requirements",
    "distributions",
    "edited_after_import",
    "export_module",
    "free_names",
    "import_bundle_code",
    "import_predictor_factory",
    "imports_in_source",
    "interpreter_folders",
    "local_modules",
    "module_location",
    "module_name_for",
    "origin",
    "place_tensors",
    "project_package",
    "python_files",
    "read_network",
    "read_object",
    "references",
    "report_code",
    "requirements",
    "skipped",
    "tensors_set_aside",
    "top_level_imports",
    "write_code",
]
