import numpy as np
import pytest
import torch

from src.model import PHYS_COLS, PCGATModel


@pytest.fixture
def model():
    torch.manual_seed(0)
    return PCGATModel().eval()


def test_forward_shapes(model):
    x = torch.randn(5, 12, 7)
    pos, vel, ho = model(x)
    assert pos.shape == (5, 2)
    assert vel.shape == (5, 2)
    assert ho.shape == (5,)
    assert torch.isfinite(pos).all() and torch.isfinite(vel).all() and torch.isfinite(ho).all()


def test_variable_ray_count(model):
    for n_rays in (1, 3, 40):
        pos, vel, ho = model(torch.randn(2, n_rays, 7))
        assert pos.shape == (2, 2) and ho.shape == (2,)


def test_ray_order_invariance(model):
    x = torch.randn(3, 9, 7)
    perm = torch.randperm(9)
    a = model(x)
    b = model(x[:, perm])
    for u, v in zip(a, b):
        assert torch.allclose(u, v, atol=1e-5)


def test_physics_bias_masked_when_disabled(model):
    x = torch.randn(4, 10, 7)
    off_before = model(x, use_phys=False)
    on_before = model(x, use_phys=True)
    with torch.no_grad():
        model.physics_proj.weight.add_(torch.randn_like(model.physics_proj.weight))
        model.physics_proj.bias.add_(torch.randn_like(model.physics_proj.bias))
    off_after = model(x, use_phys=False)
    on_after = model(x, use_phys=True)
    for u, v in zip(off_before, off_after):  # bias off: physics_proj must have no effect
        assert torch.allclose(u, v, atol=1e-6)
    assert not torch.allclose(on_before[0], on_after[0], atol=1e-4)  # bias on: it must matter


def test_physics_columns_are_three():
    assert len(PHYS_COLS) == 3 and max(PHYS_COLS) < 7
