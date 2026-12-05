<p align="center">
  <img src="https://raw.githubusercontent.com/joseenricotavares/torchstack64/main/docs/logo.png" alt="A torch in an inventory slot, sixty-four of them" width="180">
</p>

# TorchStack64

A torch is a stick and a piece of coal, and the game hands you four at a time. Stack them to
sixty-four and you stop thinking about crafting them at all. This library is that stack for PyTorch
work: made once, carried everywhere. The training loop, the precision and memory tricks, the logging, the curves, the way a trained
model is packed and later served: the parts that are the same in every project, carried once, so that
each new model only asks for what is new about it.

It grew out of writing the same epoch loop and the same "how does this model get into an API" plumbing
in project after project. It is deliberately small and written to one person's taste; it is not a
framework that tries to cover every case.

```text
           what you write                         what torchstack64 runs
  ┌──────────────────────────────┐   ┌──────────────────────────────────────────────┐
  │ a Task:                      │   │ the Trainer: epochs, batches, the device,    │
  │  how a batch becomes a loss, │──►│ bf16/fp16, accumulation, clipping, the       │
  │  how it becomes predictions, │   │ scheduler, validation, the best epoch, early │
  │  which optimizer             │   │ stopping, callbacks (MLflow, progress, plots,│
  └──────────────────────────────┘   │ EMA, checkpoints), resuming                  │
  ┌──────────────────────────────┐   │                                              │
  │ your data, a LabeledData:    │──►│ it trains on the data's batches              │
  │  raw inputs, labels, how an  │   └──────────────────────┬───────────────────────┘
  │  input is prepared, classes  │                          │ save_bundle(model, folder, data=val, predictor=...):
  └──────────────┬───────────────┘                          │ the trained model, and the data's
                 └─────────────────────────────────────────►│ preparation, classes and example
                                                            ▼ proved before it exists
                                     ┌──────────────────────────────────────────────┐
                                     │ a bundle: the network and the preparation as │
                                     │ they are, the code they need, safetensors,   │
                                     │ what was proved and the example it answered, │
                                     │ a manifest with the SHA-256 of every file    │
                                     └──────────────────────────────────────────────┘
       serving: load_trusted_predictor(source), anywhere, with nothing of the training process
       (a folder, MLflow, the Hugging Face Hub), each load checking the example again
```

## Words

| Word | What it is |
|---|---|
| **Task** | Your code: `configure_optimization`, `training_step`, `validation_step`. Any object with these methods; a dataclass, so its fields are recorded |
| **OptimConfig** | The optimizer's settings a task holds: learning rate, optimizer, weight decay, warm-up |
| **Step** | What a step returns: the loss, and while validating the predictions, the targets, the ids and extra `logs` |
| **Trainer** | Runs a task on a model. |
| **FitConfig** | The loop's knobs only: epochs, monitor, patience, precision, accumulation, clipping, device, seed |
| **Monitor** | What picks the best epoch and stops early: the validation loss, or any `Metric` |
| **Callback** | Code around the fit, on eight hooks: logging, progress, plots, checkpoints, model checks |
| **Tuner** | Runs a hyperparameter search: one fit per trial, with Optuna's values, keeping the best trial's trainer |
| **SearchConfig** | What a search varies (its space), in how many trials, and what prunes them |
| **LabeledData** | The data a network is trained on, kept with what made it: raw inputs, labels, the preparation and the label schema. It serves the trainer its batches and gives a bundle the rest |
| **PreparedData** | The same without labels, and the base of `LabeledData`: raw inputs and the preparation, for a network trained on its inputs alone (an autoencoder, an encoder) |
| **Bundle** | A folder with a `bundle.json` that names each file and records its checksum: the network and the preparation as they are, the code they need, and what was proved; the training–serving contract |
| **Proofs** | What `save_bundle` checks on a few validation rows before the bundle exists, and every load checks again: that the bundle answers like the model that was trained |
| **Predictor** | What serving calls: `predict(inputs)`, one answer per raw input. For a classifier's network, the library's own `TorchClassifier`; for an answer the schema does not derive, a `TorchPredictor` subclass of your own that writes `predict` |

## Installing

```bash
pip install torchstack64                    # the contract only: bundles, predictors, metrics protocol
pip install "torchstack64[training]"        # + PyTorch: the trainer
pip install "torchstack64[all]"             # every extra
```

Extras: `training` (PyTorch), `metrics` (scikit-learn), `mlflow`, `progress` (Rich), `optuna`,
`plots` (matplotlib), `hub` (Hugging Face Hub), `safetensors`, `checks` (torchtest2). Each heavy dependency is
imported only by the code that uses it, and a missing one is reported with the `pip` line that installs it.

**On a GPU machine, install PyTorch first** from the index that
[pytorch.org](https://pytorch.org/get-started/locally/) gives for your system: the default wheel on
Windows only runs on the CPU.

## Training, in four floors

Each floor gives full control of the one below, and the one below stays reachable.

**1. One line**, for `(inputs, targets)` batches and a model that returns logits:

```python
from torch import nn
from torchstack64 import FitConfig, Monitor, OptimConfig, SupervisedTask, Trainer, default_stack
from torchstack64.metrics import F1Metric

task = SupervisedTask(
    nn.CrossEntropyLoss(),
    optim=OptimConfig(lr=1e-3, warmup=0.1),
    to_preds=lambda logits: logits.argmax(dim=1),
)
config = FitConfig(epochs=20, monitor=Monitor(F1Metric("macro"), mode="max"), precision="bf16")
result = Trainer(model, task, config, default_stack()).fit(train_loader, val_loader)

result.status, result.best_epoch, result.best_score  # the model now holds the best epoch's weights
result.params["task.optim.lr"]  # how the fit was set up, recorded with or without MLflow
```

`SupervisedTask` reads a batch by position, as a tuple, a list or a named tuple: `(inputs,)`,
`(inputs, targets)` or `(inputs, targets, ids)`. Two elements are always inputs and targets, so
`(inputs, ids)` for an unlabeled set would be read as targets. For that, and for any other shape (a dict
that carries its labels, extra elements), say where the parts are with `unpack`, a function from the
batch to `(inputs, targets, ids)`:

```python
SupervisedTask(nn.CrossEntropyLoss(), unpack=lambda batch: (batch[0], None, batch[1]))  # (inputs, ids)
SupervisedTask(nn.CrossEntropyLoss(), unpack=lambda b: (b["x"], b["labels"], None))  # a dict
```

A configuration is a frozen value: an arm of an experiment is `dataclasses.replace(config, precision="fp32")`,
and the same trainer can run fold after fold, seed after seed, with nothing carried over between fits.
Every fit records how it was set up in `result.params`, flat: the `FitConfig`, the task's fields, the
device, the model's size. `MLflowLogger` logs the same parameters; without it they are still there.

**2. Your task**, for anything else: dict batches, several heads, a loss that changes after a warm-up.
The library never opens the batch; it moves it to the device and hands it to you.

```python
from dataclasses import dataclass
import torch.nn.functional as F
from torchstack64.training import (
    FitPlan,
    OptimConfig,
    Optimization,
    Step,
    StepContext,
    build_optimization,
)


@dataclass
class TwoHeadTask:
    optim: OptimConfig = OptimConfig(lr=2e-5, weight_decay=0.01, warmup=0.06)
    ratio: float = 0.5  # the first layer's rate over the last one's
    aux_weight: float = 0.3

    def configure_optimization(self, model, plan: FitPlan) -> Optimization:
        lr, blocks = self.optim.lr, list(model.encoder.layers)
        span = len(blocks) - 1
        # Param groups: the first block trains at lr * ratio, the last at lr, geometrically in between.
        # Every trainable weight must be in some group, the embeddings and the heads included.
        groups = [{"params": list(model.encoder.embeddings.parameters()), "lr": lr * self.ratio}]
        for i, block in enumerate(blocks):
            rate = lr * self.ratio ** ((span - i) / max(span, 1))
            groups.append({"params": list(block.parameters()), "lr": rate})
        groups.append({"params": list(model.heads.parameters()), "lr": lr})
        return build_optimization(self.optim, groups, plan)

    def training_step(self, model, batch, ctx: StepContext) -> Step:
        out = model(batch["input_ids"], batch["attention_mask"])
        main = F.binary_cross_entropy_with_logits(out["main"], batch["label"])
        aux = F.binary_cross_entropy_with_logits(out["aux"], batch["aux_label"])
        return Step(loss=main + self.aux_weight * aux, logs={"main": main, "aux": aux})

    def validation_step(self, model, batch, ctx: StepContext) -> Step:
        out = model(batch["input_ids"], batch["attention_mask"])
        return Step(
            loss=F.binary_cross_entropy_with_logits(out["main"], batch["label"]),
            preds={"score": out["main"].sigmoid(), "aux": out["aux"].sigmoid()},
            targets=batch["label"],
            ids=batch["post_id"],
        )
```

A task's hyperparameters are its dataclass fields, and its methods hold no number of their own: the fit
records the fields in `result.params`, and `dataclasses.replace(task, ratio=0.25)` is another arm.
`OptimConfig` and `build_optimization` cover one optimizer with a warm-up; a task that needs another
schedule builds it in `configure_optimization`, from fields of its own. A task that is not a dataclass
still runs, with a warning that its settings go unrecorded.

**3. The whole epoch**: a task with `train_epoch(trainer, loader)` runs the epoch itself, and the trainer
still validates, keeps the best epoch, stops early and calls the callbacks. `trainer.runtime` gives
`autocast()`, `backward()` and `to_device()`; `trainer.optimization_step(loss)` clips, steps and schedules.

**4. Your own loop**, with the same primitives:

```python
from torchstack64.training import Runtime, seed_everything

runtime = Runtime(precision="bf16")  # the library's default device
seed_everything(13)
for batch in loader:
    batch = runtime.to_device(batch)
    with runtime.autocast():
        loss = my_loss(model, batch)
    runtime.backward(loss)
    runtime.clip(model.parameters(), max_norm=1.0, optimizer=optimizer)
    runtime.step(optimizer)
    optimizer.zero_grad(set_to_none=True)
```

## One device setting for everything

Every part of the library that places tensors (training, evaluation, prediction, loading a model to
serve) asks the same place when it is not given a device:

```python
import torchstack64

torchstack64.current_device()  # "cuda:0" here, "mps" on a Mac, "cpu" elsewhere: "auto" resolved
torchstack64.set_device("cuda:1")  # the default for the whole process
with torchstack64.use_device("cpu"):  # just this block
    predictor = DigitsPredictor.load("artifacts/digits")
```

The environment variable `TORCHSTACK64_DEVICE=cpu` does the same without touching code. An explicit name
is a request: `"cuda"` on a machine without CUDA fails loudly instead of training on the CPU for hours.

## Callbacks

`default_stack()` gives what only watches the fit: a Rich progress panel, the training curves, and MLflow
logging (silent unless a run is active). What writes files stays off until asked for:
`checkpointing=folder` (resumed with `fit(..., resume_from=...)`).
`mlflow=` also takes the callback already configured:

```python
from functools import partial

from torchstack64 import TorchClassifier, save_bundle
from torchstack64.callbacks import MLflowLogger, default_stack

# val is the validation LabeledData (see "Packing and serving"): every fit logs its bundle, proved
logger = MLflowLogger(bundle=partial(save_bundle, data=val, predictor=TorchClassifier))
stack = default_stack(mlflow=logger)
```

`checks=True` adds `ModelChecks` (the `checks` extra): before the first step of every fit, it runs
[torchtest2](https://github.com/Hrehory/torchtest2)'s checks on the first batch the trainer draws, and finds what
keeps a network from learning while it still costs a fraction of a second. A layer that gets no gradient (never
called, or behind a `.detach()`), parameters the optimizer leaves out, a sample that leaks into the others, dropout
left on in evaluation, a network that cannot learn even one batch:

```python
from torchstack64.callbacks import ModelChecks

trainer = Trainer(model, task, config, default_stack(checks=True))  # or [..., ModelChecks(stop=True)]
```

A healthy network shows nothing. Problems are one warning, a line each, before the progress panel:

```text
WARNING torchstack64.callbacks.model_checks: model checks found 2 failures and 1 warning in 0.07 s (the whole report is in this callback's `report`):
  FAIL gradient_flow: 2/4 trainable parameter(s) get no gradient from the loss_fn (...): encoder.0.weight, encoder.0.bias
  FAIL params_change: 2/4 trainable parameter(s) did not change after an optimizer step: encoder.0.weight, encoder.0.bias
  WARN overfit_batch: the loss decreased (0.6817 -> best 0.1728, 25% of the initial value) but did not reach 10% (...)
```

It needs nothing from you and works with any task, through the task's own `training_step` and `validation_step`.
The fit is the same fit, with or without it; a resumed fit is not checked again, and in a search a problem already
reported is not repeated. `stop=True` ends the fit on a failure; `skip=` leaves checks out by name. The checks
never break a fit: if torchtest2 itself fails, the fit goes on with a warning. They look at the training set-up when it starts;
the bundle proofs look at the served model when it is saved.

Writing your own is subclassing `Callback` and overriding the hooks you need:

```python
from torchstack64.callbacks import Callback


class StopAfterMinutes(Callback):
    def __init__(self, minutes: float) -> None:
        self.minutes = minutes

    def on_epoch_end(self, trainer, result) -> None:
        if sum(trainer.history.column("seconds")) > 60 * self.minutes:
            trainer.request_stop(f"time budget of {self.minutes} minutes")
```

## Searching hyperparameters

`Tuner` runs a search with the pieces a fit already has. It takes what `Trainer` takes, except that the
network comes as its class, or as a function that builds one, since each trial needs new weights; a
`SearchConfig` says what varies, and in how many fits:

```python
from optuna.distributions import FloatDistribution
from torchstack64 import SearchConfig, Tuner

search = SearchConfig(
    space={
        "model.hidden": [64, 128, 256],  # an argument of MyNet(hidden=...): options
        "task.optim.lr": FloatDistribution(1e-4, 1e-2, log=True),  # a field of the task: a range
        "fit.clip_grad_norm": [None, 1.0],  # a field of the FitConfig
    },
    n_trials=20,
)
tuner = Tuner(MyNet, task, config, search)  # the class itself, not MyNet(...)
tuner.search(train_loader, val_loader)

tuner.best_trainer.model  # the best trial's network, with the weights of its best epoch
```

The names are the ones every fit records in `result.params`, and `model.<argument>` for what `MyNet`
takes (or what a function that builds the network takes), so a task of your own is searched like `SupervisedTask`. A wrong name, or a range whose ends the
configuration refuses, fails when the tuner is made, before anything trains. Optuna proposes the values and gives
up a trial that is already worse than the others at the same epoch; `config.seed` makes the same search give
the same trials.

**The best trial is a finished fit**: `best_trainer` evaluates, predicts and goes to `save_bundle` like any
trainer, and training again with its values gives the same weights. Train again when something changes, such
as more epochs than the search could afford:

```python
longer = {**tuner.study.best_params, "fit.epochs": 60}
final = tuner.build_trainer(longer, callbacks=default_stack())
final.fit(train_loader, val_loader)
```

**What the search found** is in `tuner.study`, Optuna's own study: `trials_dataframe()` has a row per trial,
with its values, its score and how its fit ended, and Optuna's importances and plots read it. It is there after
the stop button too, and `tuner.search(train_loader, val_loader, study=tuner.study)` goes on from it. A study of
your own, kept on disk or with another sampler, goes in the same way.

**Callbacks** given to the tuner run in every trial: the ones that change a fit, and the one that records it.
The tuner itself knows no tracker. For MLflow, open a run and give it the logger, as for a fit:

```python
import mlflow
from torchstack64.callbacks import MLflowLogger, training_curves
from torchstack64.utils import child_runs

tuner = Tuner(MyNet, task, config, search, [MLflowLogger()])
with mlflow.start_run(run_name="search") as run:
    tuner.search(train_loader, val_loader)

child_runs(run)  # one row per trial, each a run of its own nested under this one
training_curves(tuner.best_trainer.history)  # the curves of the best trial alone
```

The logger keeps parameters, curves and predictions, not weights. Save the best network once, at the end, with
`save_bundle`; `mlflow.log_artifacts(folder, artifact_path="model", run_id=run.info.run_id)` puts that bundle in
the search's run, where `load_trusted_predictor(f"runs:/{run.info.run_id}/model")` reads it.

A search whose space changes from trial to trial, or whose trial is several fits (folds), is an Optuna objective
of your own around `Trainer`.

## Shortcuts for MLflow

`torchstack64.utils` does the setup a notebook would otherwise write by hand, and hands back MLflow's own
objects, so what comes after is plain MLflow:

```python
from dataclasses import replace

import mlflow
from torchstack64 import load_trusted_predictor
from torchstack64.utils import best_run, child_runs, local_experiment

local_experiment("my-project", "outputs")  # outputs/mlflow.db, the artifacts in outputs/mlartifacts

with mlflow.start_run(run_name="arms") as arms:
    for lr in (1e-3, 3e-3):
        with mlflow.start_run(run_name=f"lr={lr:g}", nested=True):
            arm = replace(task, optim=OptimConfig(lr=lr))
            Trainer(build_model(), arm, config, [logger]).fit(train_loader, val_loader)

child_runs(arms)  # one row per arm: its parameters, metrics and status
best = best_run(arms, config.monitor)  # the best arm's run; its bundle, since this logger writes one:
predictor = load_trusted_predictor(f"runs:/{best.info.run_id}/model")
```

`best_run` leaves out the fits that failed, were interrupted or were pruned. `local_experiment` warns when the
experiment keeps its artifacts somewhere else, as after its folder was moved.

## Packing and serving

A bundle needs two things, and training already has both: the trained model, and the validation data it
was trained on. The data is a `LabeledData`: the raw inputs, their labels, the preparation (how a raw input
becomes what the network receives) and the label schema (the classes, in the order of the network's
columns). It prepares every input once, gives the trainer its batches, and later gives the bundle the
preparation, the classes and the rows it is proved on, so nothing is declared twice:

```python
import numpy as np
import torch
from torch import nn

from torchstack64 import (
    FitConfig,
    LabeledData,
    LabelSchema,
    SupervisedTask,
    TorchClassifier,
    Trainer,
    save_bundle,
)


def mlp(hidden=32):
    return nn.Sequential(nn.Linear(64, hidden), nn.ReLU(), nn.Linear(hidden, 10))


def to_network(images):  # raw inputs, 8 x 8 of 0 to 16, to what the network receives: 64 numbers of 0 to 1
    return torch.as_tensor(np.asarray(images, dtype=np.float32).reshape(len(images), 64) / 16.0)


data = LabeledData(digits.images, digits.target, prepare=to_network, schema=LabelSchema.of(range(10)))
train, val = data[train_idx], data[val_idx]  # a subset: nothing is prepared again

model = mlp(hidden=32)
task = SupervisedTask(nn.CrossEntropyLoss())
Trainer(model, task, FitConfig(epochs=15)).fit(
    train.loader(batch_size=64, shuffle=True), val.loader(batch_size=256)
)

bundle = save_bundle(
    model, "artifacts/digits", data=val, predictor=TorchClassifier, metrics={"val_f1_macro": best}
)
bundle.proofs.passed  # ('determinism', 'preparation', 'round_trip', 'outputs', 'batch', 'contract', 'labels')
```

**What the bundle keeps.** The network and the preparation travel as they are: objects, written with
PyTorch's own serialization, with the code they need beside them.

| File | What it is |
|---|---|
| `network.pt` | the network's structure (its layers, a dropout's rate, a temperature set after training), every weight left empty |
| `weights.safetensors` | every weight and buffer, by name: reading them never runs code |
| `prepare.pt` | the preparation, with what it learned: a vocabulary, a scaler's mean, a tokenizer |
| `reading.json` | how a classifier's outputs are read: as logits or as probabilities (a classifier's bundle only) |
| `code/` | the classes and functions the network and the preparation are made of, when they are the project's: a module written from the notebook's cells, or the project's package as it is on disk |
| `proofs/example.json` | the rows the bundle was proved on, and what it answered |
| `bundle.json` | the manifest: the classes, the predictor that reads the bundle, the packages to install (`requires`), what was proved, and the SHA-256 of every file |

The function that made the network is not needed: the network carries its own structure. A preparation that
learned something keeps it inside, `functools.partial(encode, vocabulary=vocabulary)`, or a tokenizer
object: a value built at run time and read as a global by the code would be what this process holds and
the bundle does not, so it is refused when the bundle is saved, with the way to pass it.

The outputs are read as logits, as a network trained with `CrossEntropyLoss` or `BCEWithLogitsLoss` answers
them: a softmax over one column per class, a sigmoid over the one column of a binary network. A network
that ends in a softmax or a sigmoid is saved with `outputs="probabilities"`; without it, the save refuses
the bundle, because the outputs on the example already look like probabilities, and it refuses the
opposite mistake too (`outputs="probabilities"` on a network that answers logits), saying which row is not
one of probabilities. The log line of the save says how the outputs were read and whether `outputs=` said
so (`outputs read as logits (the default)`). The bundle is read by the library's own `TorchClassifier`,
whose `predict` and `predict_proba` are derived from the outputs, the schema and its threshold. The class
that serves the bundle is always said, `predictor=TorchClassifier` here: a network is not assumed to be a
classifier, so a save without `predictor=` is refused, with the three classes it can be.

**`save_bundle` proves the bundle before it exists**, on 32 rows drawn from the data with a fixed seed. The
bundle is written in a staging folder, read back from there the way a service reads it, and proved
against the trained model; only then is it moved into place. A proof that fails leaves no bundle, and the
one already in the folder untouched, and its `ProofError` names the proof, the first example that differs
and by how much:

| Proof | What it refuses |
|---|---|
| `determinism` | something random left on when serving (`F.dropout` without `training=self.training`) |
| `preparation` | a preparation that, read back from the bundle, prepares differently: its state did not travel |
| `round_trip` | a network that, read back, answers differently: something it computes with did not travel |
| `outputs` | outputs that do not fit the reading: a softmax or a sigmoid read twice, the wrong number of columns |
| `answers` | for a model of its own class, what the trained model answers (its `trained_predict`) against the bundle |
| `batch` | an answer that depends on the rest of the call: a mask that does not reach the network, padding on the side it reads, a BatchNorm in training mode, a scaler fitted on each request |
| `contract` | one answer per input, labels in the schema, a row of probabilities per input that sums to 1 |
| `labels` | classes in another order than training encoded them |
| `units` | a regression that answers in the units its loss saw, not the labels' |

Two mistakes the proofs used to catch cannot happen any more. The preparation and the classes are given
once, to the data training uses: there is no second copy of them to disagree. Whoever prepared the data
another way says what training fed (`LabeledData(..., prepared=X)`, or `targets=`), and a preparation or a
schema that does not reproduce it is refused when the data is made, before any training.

**Serving.** The bundle is read anywhere, with nothing but the bundle and the packages its manifest lists.
Who brings the code decides the call:

| Who brings the code | How the bundle is loaded |
|---|---|
| the bundle, and you trust where it came from | `load_trusted_predictor(folder)` |
| you (the service), for a network | `TorchClassifier.load(folder, network=..., prepare=...)`, or your own subclass |
| you, for a model that is not a network | `MyPredictor.load(folder)` |
| you, with any other way to run the model | `ArtifactBundle.read(folder, verify=True)`, build the predictor, and `check_example(predictor, bundle)` |

```python
from torchstack64 import load_trusted_predictor

predictor = load_trusted_predictor("artifacts/digits")  # a folder
predictor = load_trusted_predictor("hf://me/my-model@v0.1.0")  # the Hub, at a pinned revision
predictor = load_trusted_predictor("runs:/<run id>/model")  # an MLflow run
predictor.predict(images)  # [3, 7, 1, ...]
```

`load_trusted_predictor` runs the bundle's code, as importing a module does, so it is for a bundle from a
source you trust; it happens only after every file matched its checksum and every package in `requires` was
found installed (a missing one is refused with its `pip` line). A service that does not trust the bundle
brings the code itself:

```python
from torchstack64 import TorchClassifier
from digits_mlp.model import mlp  # the service's own code, installed in it
from digits_mlp.preparation import to_network

predictor = TorchClassifier.load("artifacts/digits", network=mlp(128), prepare=to_network)
```

The bundle's weights go in the network the service built, which must have the same tensor names and shapes
(a network that does not fit is refused, naming what differs); nothing the bundle carries as code is read.
If the preparation learned something in training (a vocabulary, a scaler), it has to be the same one.
**Every load answers the example again** and compares, whoever brought the code: a service whose code, a
dependency or the device changed since the save (a later version of its network, say) is refused when it
starts, before it answers anyone.

**A class of your own** is written only for an answer the schema does not derive, such as the rule of an
ordinal scale, and given as `predictor=` in place of `TorchClassifier`: a subclass of `TorchPredictor` (the
base `TorchClassifier` is built on, and which answers nothing itself) writes `predict` (and
`predict_proba`), with `self.network`, `self.prepare`, `self.label_schema` and `self.forward` at hand, and
travels in the bundle: `save_bundle(model, folder, data=val, predictor=Stars)`. A model the library does not run itself
(scikit-learn, LightGBM) has a `BundlePredictor` subclass: `pack(model)` returns what goes in the bundle by
logical name (a state dict becomes safetensors, a `dict` JSON, a `str` text, a `Path` a copy),
`unpack(bundle, device)` builds the predictor back, `predict` answers, and `trained_predict(model, rows)`
says what the trained model answers, which the save proves the bundle against (a PyTorch network needs
none: the library runs it itself). `save_bundle(model, folder, data=val, predictor=MyPredictor)` writes it,
and `MyPredictor.load(folder)` reads it with the class at hand, with nothing to trust.

**Data without labels.** A network trained on its inputs alone (an autoencoder, a contrastive encoder, a
masked language model) takes a `PreparedData`, the base of `LabeledData`: the raw inputs and the
preparation, prepared once, in batches of `(prepared,)`. The task makes what the loss compares out of the
inputs; for an autoencoder, `SupervisedTask(nn.MSELoss(), unpack=lambda batch: (batch[0], batch[0], None))`.
With no classes, a `TorchPredictor` subclass writes what the bundle answers (an embedding, a reconstruction
error), and the proofs that compare labels say they did not run:

```python
data = PreparedData(images, prepare=to_network)
train, val = data[train_idx], data[val_idx]
Trainer(model, task, FitConfig(epochs=15)).fit(
    train.loader(batch_size=64, shuffle=True), val.loader(batch_size=256)
)
save_bundle(model, "artifacts/autoencoder", data=val, predictor=ReconstructionError)
```

Every way out is written, kept in the bundle and repeated in the log: `batch_dependent=True` says an answer
depends on its call on purpose; `load_trusted_predictor(..., check_example=False)` skips the check of one load.

Everything works the same in a notebook: the classes and functions of the cells that the network and the
preparation are made of are written as a module of the bundle, with what they take from the other cells.
What has no code to write (a lambda, a function made inside another, a value built at run time and read as
a global) is refused by name when the bundle is saved.

To see that a bundle is enough on its own, load it where neither the training process nor your project's
files are: a new interpreter, started with `python -P` from an empty folder, in an environment that has
`torchstack64` but not your project (an editable install of the project would make it importable there and
hide what the bundle lacks). `load_trusted_predictor(folder)` there answers the bundle's own example, and a
module left out of the bundle, or a value the training process holds and the bundle does not, fails there
instead of in the service.

## Logging

The library logs through the standard `logging` module under the `torchstack64` logger, and everything it
warns about is one of those records. With nothing configured, as in a notebook or a plain script,
warnings and errors appear on stderr with their level and logger. Once an application configures
logging, before or after importing the library, its own handlers receive every record and the library's
stays silent. The root logger is never touched.

`TORCHSTACK64_LOG_LEVEL=INFO` shows each fit's start and end without touching code, and `DEBUG` every
epoch. From a notebook:

```python
import sys

import torchstack64.utils

torchstack64.utils.set_verbosity("INFO")  # the same, from code

with torchstack64.utils.quiet():  # a loop of fits: only warnings and errors inside the block
    ...

torchstack64.utils.enable_console("INFO", stream=sys.stdout)  # another stream, or another format
torchstack64.utils.disable_console()  # undoes it, the level included
```

A warning about the setup, which every fit of a loop would repeat (a task that is not a dataclass, a
loader with no `len()`), is given once per process.