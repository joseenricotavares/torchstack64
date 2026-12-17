# Changelog

What changed in each version, newest first. A pull request that bumps `version` in
`pyproject.toml` adds the section of that version here. A change takes a line or two: what changed
for the reader, not how it works.

## 0.3.2

- In a notebook, `HistoryPlot` shows the training curves in the cell when the fit ends, `default_stack()`
  included, with nothing to turn on: `display` is now `"auto"`. The figure goes as an image; before, a
  notebook without matplotlib's inline backend showed it as a line of text.
- `RichProgress` prints its last panel once when the fit ends: the live one no longer stays above it.

## 0.3.1

- `ModelChecks` cuts the batch to `rows` only when every tensor in it has the same number of samples, on
  `batch_dim=` when given. Any other batch (a graph, targets per image, ids beside the tensors) is checked
  whole instead of broken into false failures, and the summary says so.
- `ModelChecks` runs the task's steps in the fit's precision. fp16 is still checked in float32, because
  torchtest2 runs the backward pass without the fit's gradient scaler.

## 0.3.0

The package is now `torchstack64`, and its API changes; nothing it could do before is lost.

- `import torchstack64` replaces `import dlkit`. The base install has no dependency at all: PyTorch,
  scikit-learn and the rest are extras (`training`, `metrics`, `mlflow`, `progress`, `optuna`,
  `plots`, `hub`, `safetensors`, `all`), and a missing one is reported with the `pip` line.
- `Trainer(model, task, config, callbacks)` replaces subclassing `NNTrainer`: the trainer runs the batch
  loop, and a task says how a batch becomes a loss and predictions. `SupervisedTask` covers
  `(inputs, targets)` batches in one line, and `unpack=` says where the parts are in any other batch
  (a dict with labels, ids without targets); a task with `train_epoch` still runs a whole epoch itself.
- `FitConfig` holds the loop's knobs: mixed precision (`bf16`, `fp16`), gradient accumulation,
  clipping, seed, device. Model hyperparameters stay in the task; `OptimConfig` holds the optimizer's
  (learning rate, weight decay, warm-up), for `SupervisedTask` and, through `build_optimization`, any task.
- `fit()` returns a `FitResult` with how the fit ended and, in `params`, how it was set up, with or
  without MLflow. The model ends with the best epoch's weights even after an error or an interruption,
  and the best weights wait on the CPU instead of the GPU.
- Eight callback hooks instead of three, `on_train_batch_begin` among them; callbacks stop a fit with
  `trainer.request_stop()`.
- New: `ModelChecks` (the `checks` extra, torchtest2), also `default_stack(checks=True)`: before the first step,
  it checks the first batch for what keeps a network from learning (a layer with no gradient, parameters
  the optimizer leaves out), for any task, and stays silent when all is well.
- `MLflowLogger`, `RichProgress` and `HistoryPlot` replace the old callbacks, and
  `default_stack()` replaces `build()`, with MLflow on only when a run is active; it also takes a
  configured `MLflowLogger`, and adds `Checkpointing` when asked. Nothing is written
  in the current folder any more, and matplotlib's backend is left alone.
- `Tuner(MyNet, task, config, SearchConfig(space=..., n_trials=...))` runs a hyperparameter search with
  Optuna, pruning included, and replaces the Optuna callback. It takes the network's class, or a function that
  builds one, and the search varies its arguments. The best trial's trainer is kept, trained. With an
  `MLflowLogger` among its callbacks, each trial gets a run nested under the active one.
- New: `Checkpointing` with
  `fit(..., resume_from=)` (a loader's own `generator=` resumes where it stopped), `linear_warmup`, `Thresholded`.
- `Monitor` gains `output` (which prediction feeds the metric) and `min_delta`.
- Predictions keep several outputs, scores and example ids.
- One device setting for the whole library: `set_device`, `use_device`, `TORCHSTACK64_DEVICE`, `"auto"`.
  Loading a model to serve now follows it too, instead of always using the CPU.
- Bundles: a new manifest with the SHA-256 of every file, metadata and provenance; an atomic
  write that never overwrites a folder unless asked; `BundleFile.json/text/copy/tensors` (safetensors);
  `HubSource` with a pinned revision. Bundles written by `dlkit` must be written again.
- A model is saved with `save_bundle(model, folder, data=val, predictor=...)` and served with
  `load_trusted_predictor(source)`; they replace `ModelRegistry`. The network and its preparation
  travel as they are, with the project's code they need (a notebook's cells written as a module), so no
  class, architecture or example is written for a classifier.
- `LabeledData` keeps the raw inputs, the labels, the preparation and the label schema: it prepares once,
  gives the trainer its batches, and gives the bundle the preparation, the classes and the rows it is
  proved on. Data prepared another way (`prepared=`, `targets=`) is checked when it is made.
- `PreparedData`, the base of `LabeledData`, is the data of a network trained without labels (an
  autoencoder, an encoder): `save_bundle` takes it too, with a predictor class that writes `predict`.
- `save_bundle` proves the bundle before it exists, on 32 validation rows, and refuses one that does not
  answer like the trained model (`ProofError`); every load checks the example again. Outputs are read as
  logits unless `outputs="probabilities"`; the save refuses a wrong choice in either direction, in half
  precision too, and its log line says how the outputs were read and whether it was the default.
- A classifier is served by the library's own `TorchClassifier`, and `save_bundle` is always told which
  predictor serves the model (`predictor=TorchClassifier`): a network is not assumed to be a classifier. A
  class of your own is written only for an answer the schema does not derive (a `TorchPredictor` subclass
  with its own `predict`) or for a model the library does not run (a `BundlePredictor`, saved with
  a `trained_predict` of its own). Serving puts the network in evaluation and inference mode. `Predictor` and
  `ProbabilisticPredictor` are imported from `torchstack64.core`, and `Predictor` takes the type of its
  answers as a second parameter.
- `LabelSchema` takes a `threshold` for a binary schema, and gains `of`, `encode`, `decode` and `decide`.
  It lives in `torchstack64.core`, and is also imported from `torchstack64` and `torchstack64.artifacts`.
- `MLflowLogger(bundle=partial(save_bundle, data=val, predictor=TorchClassifier))` refuses a writer without
  its data or its predictor when the fit begins, not after it.
- Reading a bundle's network and preparation runs code, so `load_trusted_predictor(folder)` is for a bundle
  from a source you trust, after every file matched its checksum. A service that does not trust a bundle
  brings the code itself: `TorchClassifier.load(folder, network=..., prepare=...)` places the bundle's
  weights in the network it built, and `check_example` checks a predictor made some other way.
- The manifest lists the packages the bundle's code and objects need (`requires`); one that is not
  installed is refused with its `pip` line, before the code runs.
- A source is a folder, an object, or a text: `"hf://<repo>@<revision>"`, `"runs:/<run id>/model"`.
  `MLflowRunSource` no longer changes the process's tracking URI.
- A file edited after it was imported is reported when saving and refused when its code is read back
  (a network's bundle is read back while it is saved).
- An error taxonomy named by what each error asks for; `path_for` raises `UnknownArtifactError`
  instead of a raw `KeyError`. The errors and `require` live in `torchstack64.core`.
- The library logs under `torchstack64`, its warnings included. With nothing configured, warnings and
  errors reach stderr; an application's own logging takes over when it has one; `TORCHSTACK64_LOG_LEVEL`
  or `torchstack64.utils.set_verbosity()` shows more.
- `torchstack64.utils`, shortcuts that hand back MLflow's own objects: `local_experiment` (a store in one
  folder; it warns when the artifacts are kept elsewhere), `child_runs` and `best_run`.
  `torchstack64.utils.quiet()` mutes a loop of fits.
- The metrics are in `torchstack64.metrics`, and `Metric`, `Evaluator` and `EvaluationResult` in
  `torchstack64.core`; `flatten_params` is in `torchstack64.training`. `log_evaluation` is gone:
  `mlflow.log_metrics({f"test_{name}": value for name, value in result.values.items()})` does the same.
  CI publishes new versions to TestPyPI and PyPI.

## 0.2.1

- The package handles missing optional plotting dependencies and missing installed metadata without
  crashing, so the library still imports and the training history callback can keep local files safely.

## 0.2.0

- The library arrives as it stood in its first home, unchanged: the training loop and its callbacks,
  the evaluation primitives, the artifact bundle and the predictor contract, with their tests and the
  MIT license. The package is still imported as `dlkit`.
- The README opens with the logo and what TorchStack64 is for.

## 0.1.1

Shorten the package docstring lines so lint passes.
