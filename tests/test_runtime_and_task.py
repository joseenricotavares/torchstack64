import logging
import random
from collections import namedtuple
from dataclasses import dataclass

import numpy
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader

from torchstack64.training import (
    FitPlan,
    OptimConfig,
    Optimization,
    Runtime,
    Step,
    StepContext,
    SupervisedTask,
    Weights,
    build_optimization,
    seed_everything,
    to_device,
)
from torchstack64.training.runtime import Randomness
from torchstack64.training.runtime.precision import Bf16, Fp16, Fp32, policy_for
from torchstack64.training.task.supervised import describe_batch, split_batch
from torchstack64.training.trainer.adapters import as_optimization, as_step, plan_for

CTX = StepContext(epoch=1, optimization_step=0, batch_index=0, training=True, device=torch.device("cpu"))


class Recorder:
    def __init__(self) -> None:
        self.moved_to = None

    def to(self, device):
        self.moved_to = device
        return self


@dataclass(frozen=True)
class Batch:
    x: torch.Tensor
    name: str


Pair = namedtuple("Pair", ["a", "b"])


def test_to_device_walks_every_container_and_leaves_the_rest() -> None:
    recorder = Recorder()
    batch = {
        "ids": ["p1", "p2"],
        "x": torch.ones(2),
        "nested": (torch.zeros(1), [torch.ones(1), 3]),
        "pair": Pair(torch.ones(1), "keep"),
        "dc": Batch(torch.ones(1), "post"),
        "encoding": recorder,
    }
    moved = to_device(batch, "cpu")
    assert moved["ids"] == ["p1", "p2"]
    assert isinstance(moved["pair"], Pair) and moved["pair"].b == "keep"
    assert isinstance(moved["dc"], Batch) and moved["dc"].name == "post"
    assert moved["nested"][1][1] == 3
    assert recorder.moved_to == torch.device("cpu")
    assert to_device("text", "cpu") == "text"


def test_seed_everything_makes_every_generator_repeat() -> None:
    def draw():
        return random.random(), numpy.random.rand(), torch.rand(1).item()

    generator = seed_everything(7)
    first, from_generator = draw(), torch.rand(1, generator=generator).item()
    generator = seed_everything(7)
    assert draw() == first
    assert torch.rand(1, generator=generator).item() == from_generator


def test_state_dict_copies_are_independent_of_the_model() -> None:
    model = nn.Linear(2, 1)
    weights = Weights(model)
    copy = weights.cpu_copy()
    on_device = weights.device_copy()
    with torch.no_grad():
        model.weight.add_(1.0)
    assert not torch.equal(copy["weight"], model.weight)
    assert not torch.equal(on_device["weight"], model.weight)
    assert weights.count() == (3, 3)


def test_count_separates_the_trainable_parameters_and_leaves_the_buffers_out() -> None:
    model = nn.Sequential(nn.Linear(3, 2), nn.BatchNorm1d(2))
    assert Weights(model).count() == (12, 12)
    for parameter in model[0].parameters():
        parameter.requires_grad_(False)
    assert Weights(model).count() == (12, 4)


def test_fp32_autocast_is_a_no_op_and_bf16_casts() -> None:
    linear = nn.Linear(4, 4)
    with Runtime("cpu", "fp32").autocast():
        assert linear(torch.randn(2, 4)).dtype == torch.float32
    with Runtime("cpu", "bf16").autocast():
        assert linear(torch.randn(2, 4)).dtype == torch.bfloat16
    with pytest.raises(ValueError):
        Runtime("cpu", "fp8")  # type: ignore[arg-type]
    assert "cpu" in repr(Runtime("cpu"))


def test_clipping_returns_the_norm_before_clipping() -> None:
    model = nn.Linear(1, 1, bias=False)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    runtime = Runtime("cpu")
    runtime.backward((model.weight * 100).sum())
    assert runtime.clip(model.parameters(), None, optimizer) is None
    norm = runtime.clip(model.parameters(), 1.0, optimizer)
    assert norm.item() == pytest.approx(100.0)
    assert model.weight.grad.norm().item() == pytest.approx(1.0, rel=1e-4)
    assert runtime.step(optimizer) is True


def test_fp16_scales_the_loss_and_skips_a_step_with_infinite_gradients() -> None:
    model = nn.Linear(1, 1, bias=False)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    runtime = Runtime("cpu", "fp16")
    assert runtime.scaler is not None
    before = model.weight.detach().clone()
    runtime.backward(model.weight.sum() * float("inf"))
    assert runtime.step(optimizer) is False
    assert torch.equal(model.weight, before)
    optimizer.zero_grad()
    runtime.backward(model.weight.sum())
    runtime.clip(model.parameters(), 10.0, optimizer)
    assert runtime.step(optimizer) is True
    state = runtime.state_dict()
    restored = Runtime("cpu", "fp16")
    restored.load_state_dict(state)
    assert restored.scaler.get_scale() == runtime.scaler.get_scale()


def test_each_precision_is_its_own_policy() -> None:
    cpu = torch.device("cpu")
    assert type(policy_for("fp32", cpu)) is Fp32
    assert type(policy_for("bf16", cpu)) is Bf16
    assert type(policy_for("fp16", cpu)) is Fp16
    assert policy_for("fp32", cpu).scaler is None and policy_for("bf16", cpu).scaler is None
    assert policy_for("fp16", cpu).scaler is not None
    with pytest.raises(ValueError, match="fp8"):
        policy_for("fp8", cpu)  # type: ignore[arg-type]


def test_only_fp16_scales_gradients_and_has_state_to_keep() -> None:
    cpu = torch.device("cpu")
    model = nn.Linear(1, 1, bias=False)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    for precision in ("fp32", "bf16"):
        policy = policy_for(precision, cpu)  # type: ignore[arg-type]
        model.weight.grad = None
        policy.backward(model.weight.sum() * 4)
        policy.unscale(optimizer)
        assert model.weight.grad.item() == 4.0
        assert policy.state_dict() is None
    model.weight.grad = None
    scaled = policy_for("fp16", cpu)
    scaled.backward(model.weight.sum() * 4)
    assert model.weight.grad.item() > 4.0  # the loss was scaled up before the backward pass
    scaled.unscale(optimizer)
    assert model.weight.grad.item() == 4.0
    assert scaled.state_dict() is not None


def test_a_gpu_without_native_bf16_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda including_emulation=True: False)
    with pytest.raises(ValueError, match="native bf16"):
        policy_for("bf16", torch.device("cuda"))
    assert type(policy_for("bf16", torch.device("cpu"))) is Bf16


def test_a_state_saved_under_another_precision_resumes_with_a_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    saved = Runtime("cpu", "fp16").state_dict()
    assert saved["precision"] == "fp16" and saved["scaler"] is not None
    assert Runtime("cpu").state_dict() == {"precision": "fp32", "scaler": None}
    with caplog.at_level(logging.WARNING):
        Runtime("cpu", "fp16").load_state_dict(saved)
    assert caplog.text == ""
    with caplog.at_level(logging.WARNING):
        Runtime("cpu").load_state_dict(saved)
    assert "fp16" in caplog.text and "fp32" in caplog.text


def test_the_generators_come_back_as_they_were_captured() -> None:
    def draw():
        return random.random(), numpy.random.rand(), torch.rand(1).item()

    seed_everything(3)
    state = Randomness().state_dict()
    first = draw()
    assert draw() != first
    Randomness().load_state_dict(state)
    assert draw() == first


def test_a_data_loaders_own_generator_comes_back_as_it_was_captured(tmp_path) -> None:
    loader = DataLoader(range(8), batch_size=8, shuffle=True, generator=torch.Generator().manual_seed(1))

    def order() -> list[int]:
        return next(iter(loader)).tolist()

    order()
    torch.save(Randomness({"train": loader}).state_dict(), tmp_path / "rng.pt")
    state = torch.load(tmp_path / "rng.pt", weights_only=True)
    first = order()
    assert order() != first
    Randomness({"train": loader}).load_state_dict(state)
    assert order() == first


def test_a_loader_that_draws_from_the_global_generator_adds_nothing_to_the_state() -> None:
    state = Randomness({"train": DataLoader(range(4), shuffle=True), "val": [1, 2]}).state_dict()
    assert not [name for name in state if name.startswith("loader")]


def test_a_saved_loader_generator_is_skipped_when_the_loader_has_none_now() -> None:
    own = DataLoader(range(4), shuffle=True, generator=torch.Generator().manual_seed(2))
    state = Randomness({"train": own}).state_dict()
    Randomness({"train": DataLoader(range(4), shuffle=True)}).load_state_dict(state)
    Randomness({"train": [1, 2, 3]}).load_state_dict(state)
    Randomness().load_state_dict(state)


def test_a_state_with_only_some_of_the_generators_puts_back_those() -> None:
    random.seed(1)
    saved = Randomness().state_dict()["python"]
    first = random.random()
    Randomness().load_state_dict({"python": saved})
    assert random.random() == first
    Randomness().load_state_dict({})


def test_without_numpy_the_generators_are_seeded_and_captured_without_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("torchstack64.training.runtime.randomness.is_installed", lambda name: False)
    seed_everything(5)
    state = Randomness().state_dict()
    assert "numpy" not in state
    first = random.random()
    Randomness().load_state_dict(state)
    assert random.random() == first


def _fake_xpu_and_mps(monkeypatch: pytest.MonkeyPatch) -> dict:
    """An XPU with two devices and an MPS device, as stand-ins; returns what was put back into them."""
    restored: dict = {}
    monkeypatch.setattr(torch.xpu, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.xpu,
        "get_rng_state_all",
        lambda: [torch.tensor([1], dtype=torch.uint8), torch.tensor([2], dtype=torch.uint8)],
    )
    monkeypatch.setattr(torch.xpu, "set_rng_state_all", lambda states: restored.update(xpu=list(states)))
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    monkeypatch.setattr(torch.mps, "get_rng_state", lambda: torch.tensor([3], dtype=torch.uint8))
    monkeypatch.setattr(torch.mps, "set_rng_state", lambda state: restored.update(mps=state))
    return restored


def test_every_accelerator_the_machine_has_keeps_its_generator(monkeypatch: pytest.MonkeyPatch) -> None:
    restored = _fake_xpu_and_mps(monkeypatch)
    state = Randomness().state_dict()
    assert {"xpu", "mps"} <= set(state)
    Randomness().load_state_dict(state)
    assert [t.item() for t in restored["xpu"]] == [1, 2]
    assert restored["mps"].item() == 3


def test_accelerator_generators_survive_the_file_a_training_state_is_saved_in(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    restored = _fake_xpu_and_mps(monkeypatch)
    torch.save(Randomness().state_dict(), tmp_path / "rng.pt")
    Randomness().load_state_dict(torch.load(tmp_path / "rng.pt", weights_only=True))
    assert [t.item() for t in restored["xpu"]] == [1, 2] and restored["mps"].item() == 3


def test_a_state_from_a_machine_with_an_accelerator_this_one_lacks_still_restores(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = Randomness().state_dict()
    state["mps"] = torch.tensor([3], dtype=torch.uint8)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)

    def refuse(_state) -> None:
        raise AssertionError("the MPS generator was restored on a machine without MPS")

    monkeypatch.setattr(torch.mps, "set_rng_state", refuse)
    Randomness().load_state_dict(state)  # the absent accelerator is skipped


def test_the_plan_counts_optimization_steps() -> None:
    assert plan_for([1] * 10, epochs=3, accumulate=4) == FitPlan(epochs=3, batches_per_epoch=10, accumulate=4)
    plan = plan_for([1] * 10, epochs=3, accumulate=4)
    assert plan.optimization_steps_per_epoch == 3 and plan.total_optimization_steps == 9
    unknown = plan_for(iter([1, 2]), epochs=2)
    assert unknown.optimization_steps_per_epoch is None and unknown.total_optimization_steps is None


def test_steps_and_optimizations_accept_the_short_forms() -> None:
    loss = torch.tensor(1.0)
    assert as_step(loss).loss is loss
    step = Step(loss=loss)
    assert as_step(step) is step
    with pytest.raises(TypeError):
        as_step(1.0)  # type: ignore[arg-type]
    optimizer = torch.optim.SGD([nn.Parameter(torch.zeros(1))], lr=0.1)
    assert as_optimization(optimizer).optimizer is optimizer
    with pytest.raises(TypeError):
        as_optimization("adam")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        Optimization(optimizer, interval="batch")  # type: ignore[arg-type]


def test_batches_are_split_by_position() -> None:
    x, y, ids = torch.ones(1), torch.zeros(1), ["a"]
    assert split_batch((x,)) == (x, None, None)
    assert split_batch((x, y)) == (x, y, None)
    assert split_batch([x, y, ids]) == (x, y, ids)
    assert split_batch({"input_ids": x}) == ({"input_ids": x}, None, None)
    assert split_batch(Pair(x, y)) == (x, y, None)  # a named tuple is read by position too


def test_describe_batch_names_the_type_and_the_length_or_keys() -> None:
    x = torch.ones(1)
    assert describe_batch((x, x, x, x)) == "a tuple of length 4"
    assert describe_batch(Pair(x, x)) == "a Pair of length 2"
    assert describe_batch({"input_ids": x, "labels": x}) == "a dict with keys ['input_ids', 'labels']"
    assert describe_batch({str(i): x for i in range(10)}).endswith(", ...]")
    assert describe_batch(x) == "a Tensor"


def test_a_batch_the_task_cannot_read_is_described_in_the_error() -> None:
    model = nn.Linear(2, 3)
    task = SupervisedTask(nn.CrossEntropyLoss())
    x, y = torch.randn(4, 2), torch.tensor([0, 1, 2, 0])
    with pytest.raises(ValueError, match=r"a dict with keys \['x', 'labels'\].*unpack="):
        task.training_step(model, {"x": x, "labels": y}, CTX)
    with pytest.raises(ValueError, match=r"a tuple of length 4.*unpack="):
        task.training_step(model, (x, y, y, y), CTX)


def test_unpack_says_where_the_parts_of_any_batch_are() -> None:
    model = nn.Linear(2, 3)
    x, y, ids = torch.randn(4, 2), torch.tensor([0, 1, 2, 0]), torch.tensor([10, 11, 12, 13])

    labelled = SupervisedTask(nn.CrossEntropyLoss(), unpack=lambda b: (b["x"], b["labels"], None))
    assert labelled.training_step(model, {"x": x, "labels": y}, CTX).dim() == 0

    # ids without labels: by position, a pair would be read as (inputs, targets)
    unlabeled = SupervisedTask(
        nn.CrossEntropyLoss(), to_preds=lambda z: z.argmax(dim=1), unpack=lambda b: (b[0], None, b[1])
    )
    step = unlabeled.predict_step(model, (x, ids), CTX)
    assert step.targets is None and torch.equal(step.ids, ids)
    plain = SupervisedTask(nn.CrossEntropyLoss(), to_preds=lambda z: z.argmax(dim=1))
    assert plain.predict_step(model, (x, ids), CTX).ids is None  # the trap unpack exists for

    with pytest.raises(ValueError, match="unpack found no targets.*a tuple of length 2"):
        unlabeled.training_step(model, (x, ids), CTX)
    broken = SupervisedTask(nn.CrossEntropyLoss(), unpack=lambda b: (b[0], b[1]))  # type: ignore[arg-type,return-value]
    with pytest.raises(TypeError, match=r"unpack must return \(inputs, targets, ids\).*a tuple of length 2"):
        broken.training_step(model, (x, y), CTX)


def test_the_supervised_task_trains_validates_and_predicts() -> None:
    model = nn.Linear(3, 2)
    task = SupervisedTask(
        nn.CrossEntropyLoss(), optim=OptimConfig(lr=0.1), to_preds=lambda logits: logits.argmax(dim=1)
    )
    x, y = torch.randn(4, 3), torch.tensor([0, 1, 1, 0])
    assert task.training_step(model, (x, y), CTX).dim() == 0
    step = task.validation_step(model, (x, y, ["a", "b", "c", "d"]), CTX)
    assert step.preds.shape == (4,) and step.ids == ["a", "b", "c", "d"]
    unlabeled = task.predict_step(model, (x,), CTX)
    assert unlabeled.targets is None and unlabeled.preds.shape == (4,)
    with pytest.raises(ValueError, match="a tuple of length 1"):
        task.training_step(model, (x,), CTX)


def test_dict_inputs_go_to_the_model_as_keyword_arguments() -> None:
    class Keywords(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.linear = nn.Linear(2, 1)

        def forward(self, *, features):
            return self.linear(features).squeeze(-1)

    task = SupervisedTask(nn.BCEWithLogitsLoss())
    loss = task.training_step(Keywords(), ({"features": torch.randn(3, 2)}, torch.ones(3)), CTX)
    assert loss.dim() == 0


def test_the_supervised_task_builds_its_optimizer_and_warm_up(caplog: pytest.LogCaptureFixture) -> None:
    model = nn.Linear(2, 2)

    def built(**optim):
        task = SupervisedTask(nn.MSELoss(), optim=OptimConfig(**optim))
        return task.configure_optimization(model, FitPlan(2, 5))

    plain = built(lr=0.01, optimizer="sgd")
    assert isinstance(plain.optimizer, torch.optim.SGD) and plain.scheduler is None
    assert isinstance(built(optimizer=torch.optim.RMSprop).optimizer, torch.optim.RMSprop)
    warm = built(warmup=0.2)
    assert warm.scheduler is not None and warm.interval == "step"
    blind = build_optimization(OptimConfig(warmup=0.2), model.parameters(), FitPlan(2, None))
    again = build_optimization(OptimConfig(warmup=0.2), model.parameters(), FitPlan(2, None))
    assert blind.scheduler is None and again.scheduler is None
    assert caplog.text.count("no len()") == 1  # once per process, not once per fit
    with pytest.raises(ValueError, match="unknown optimizer"):
        built(optimizer="lion")


def test_build_optimization_takes_param_groups_whose_own_settings_win() -> None:
    model = nn.Sequential(nn.Linear(2, 2), nn.Linear(2, 1))
    groups = [{"params": model[0].parameters(), "lr": 0.5}, {"params": model[1].parameters()}]
    built = build_optimization(OptimConfig(lr=0.1, weight_decay=0.01), groups, FitPlan(1, 4))
    assert [group["lr"] for group in built.optimizer.param_groups] == [0.5, 0.1]
    assert all(group["weight_decay"] == 0.01 for group in built.optimizer.param_groups)
