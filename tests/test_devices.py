import types

import pytest
import torch

import torchstack64
from torchstack64 import devices
from torchstack64.core import DeviceUnavailableError
from torchstack64.devices import hardware, resolve_torch_device, selection
from torchstack64.training import FitConfig, Runtime


def test_auto_is_the_default_and_resolves_to_what_the_machine_has(monkeypatch) -> None:
    expected = "cuda:0" if torch.cuda.is_available() else hardware.best_available()
    assert torchstack64.current_device() == expected
    monkeypatch.setattr(selection, "best_available", lambda: "cuda:7")  # with nothing set, "auto" asks it
    assert torchstack64.current_device() == "cuda:7"


def test_the_process_default_wins_over_the_environment(monkeypatch) -> None:
    monkeypatch.setenv(selection.ENV_VAR, "cuda:1")
    assert torchstack64.current_device() == "cuda:1"
    torchstack64.set_device("cpu")
    assert torchstack64.current_device() == "cpu"
    torchstack64.set_device(None)
    assert torchstack64.current_device() == "cuda:1"


def test_use_device_wins_inside_its_block_and_restores_after() -> None:
    torchstack64.set_device("mps")
    with torchstack64.use_device("cpu") as inside:
        assert inside == "cpu"
        assert torchstack64.current_device() == "cpu"
    assert torchstack64.current_device() == "mps"


def test_an_explicit_device_wins_over_every_default() -> None:
    torchstack64.set_device("cuda")
    assert torchstack64.current_device("cpu") == "cpu"
    assert torchstack64.current_device(" CPU ") == "cpu"


def test_names_are_checked_where_they_are_given(monkeypatch) -> None:
    with pytest.raises(ValueError, match="'auto', 'cpu'"):
        torchstack64.set_device("gpu")
    with pytest.raises(ValueError):
        FitConfig(device="tpu")
    with pytest.raises(ValueError):
        torchstack64.current_device("gpu")
    monkeypatch.setenv(selection.ENV_VAR, "nonsense")
    with pytest.raises(ValueError, match=selection.ENV_VAR):
        torchstack64.current_device()
    assert devices.validate_device_name(" CUDA:0 ") == "cuda:0"


def test_auto_without_pytorch_is_the_cpu(monkeypatch) -> None:
    monkeypatch.setattr(hardware, "is_installed", lambda name: False)
    assert hardware.best_available() == "cpu"


@pytest.mark.parametrize(
    ("accelerator", "expected"),
    [("cuda", "cuda:1"), ("xpu", "xpu:1"), ("mps", "mps"), ("hpu", "cpu"), (None, "cpu")],
)
def test_auto_follows_the_accelerator_pytorch_reports(monkeypatch, accelerator, expected) -> None:
    found = None if accelerator is None else types.SimpleNamespace(type=accelerator)
    monkeypatch.setattr(torch.accelerator, "is_available", lambda: found is not None)
    monkeypatch.setattr(torch.accelerator, "current_accelerator", lambda: found)
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 1)
    assert hardware.best_available() == expected
    assert torchstack64.current_device("auto") == expected


def test_each_kind_of_device_says_why_it_is_unavailable(monkeypatch) -> None:
    why = hardware.why_unavailable
    assert why(torch.device("cpu")) is None
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert "no CUDA GPU" in why(torch.device("cuda"))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    assert why(torch.device("cuda")) is None and why(torch.device("cuda:1")) is None
    assert "there are 2 CUDA devices" in why(torch.device("cuda:5"))
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    assert "MPS" in why(torch.device("mps"))
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    assert why(torch.device("mps")) is None
    monkeypatch.setattr(torch.xpu, "is_available", lambda: False)
    assert "no XPU" in why(torch.device("xpu"))
    monkeypatch.setattr(torch.xpu, "is_available", lambda: True)
    assert why(torch.device("xpu")) is None


def test_a_device_the_machine_lacks_is_refused_with_its_name_and_the_reason(monkeypatch) -> None:
    monkeypatch.setattr(torch.xpu, "is_available", lambda: False)
    with pytest.raises(DeviceUnavailableError, match="'xpu' was asked for, but no XPU") as raised:
        resolve_torch_device("xpu")
    assert raised.value.context == {"device": "xpu"}


@pytest.mark.skipif(torch.cuda.is_available(), reason="needs a machine without CUDA")
def test_asking_for_a_device_the_machine_lacks_fails_loudly() -> None:
    with pytest.raises(DeviceUnavailableError, match="no CUDA GPU"):
        resolve_torch_device("cuda")
    with pytest.raises(DeviceUnavailableError):
        Runtime("cuda:3")


def test_the_runtime_follows_the_library_default() -> None:
    with torchstack64.use_device("cpu"):
        assert Runtime().device == torch.device("cpu")
    assert resolve_torch_device(torch.device("cpu")) == torch.device("cpu")
