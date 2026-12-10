
import torch
import pytest

from sinden_beta.config import SindenConfig
from sinden_beta.model import SindenBetaForCausalLM


@pytest.fixture
def tiny_config():
    return SindenConfig(
        model_name="SINDEN-TEST",
        model_version="test-v1",
        model_family="decoder_only_dense_transformer",
        architecture="dense",
        target_parameters=0,
        vocab_size=128,
        max_sequence_length=32,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        intermediate_size=64,
    )


def test_model_forward_shapes(tiny_config):
    model = SindenBetaForCausalLM(tiny_config)
    input_ids = torch.randint(0, 128, (2, 16))

    output = model(input_ids)

    assert output["logits"].shape == (2, 16, 128)
    assert output["loss"] is None


def test_model_computes_causal_lm_loss(tiny_config):
    model = SindenBetaForCausalLM(tiny_config)
    input_ids = torch.randint(0, 128, (2, 16))

    output = model(input_ids, labels=input_ids)

    assert output["loss"] is not None
    assert torch.isfinite(output["loss"])


def test_model_backward_produces_gradients(tiny_config):
    model = SindenBetaForCausalLM(tiny_config)
    input_ids = torch.randint(0, 128, (2, 16))

    output = model(input_ids, labels=input_ids)
    output["loss"].backward()

    assert model.embed_tokens.weight.grad is not None
    assert torch.isfinite(model.embed_tokens.weight.grad).all()


def test_model_rejects_sequence_beyond_context(tiny_config):
    model = SindenBetaForCausalLM(tiny_config)
    input_ids = torch.randint(0, 128, (1, 33))

    with pytest.raises(ValueError):
        model(input_ids)
