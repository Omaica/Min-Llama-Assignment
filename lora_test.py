import torch
import torch.nn as nn

from config import LlamaConfig
from llama import Llama
from lora import LoRALinear, inject_lora, count_parameters


def test_lora():
    torch.manual_seed(42)
    cfg = LlamaConfig(
        vocab_size=256,
        dim=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        max_seq_len=32,
        dropout=0.0,
    )
    model = Llama(cfg)
    model.eval()
    tokens = torch.randint(0, 256, (2, 10))

    with torch.no_grad():
        ref_logits, ref_h = model(tokens)

    inject_lora(
        model,
        r=4,
        lora_alpha=8.0,
        lora_dropout=0.0,
        target_modules=("compute_query", "compute_key", "compute_value", "compute_output", "w1", "w2", "w3"),
    )

    # At initialization (B=0), output should match the base model
    with torch.no_grad():
        lora_logits, lora_h = model(tokens)
    assert torch.allclose(ref_logits, lora_logits, atol=1e-6), "Initial LoRA logits mismatch"
    assert torch.allclose(ref_h, lora_h, atol=1e-6), "Initial LoRA hidden states mismatch"

    # Check gradient flow: only lora_A and lora_B should have gradients
    model.train()
    logits, _ = model(tokens, targets=tokens)
    loss = logits.sum()
    loss.backward()

    lora_layers = [m for m in model.modules() if isinstance(m, LoRALinear)]
    assert len(lora_layers) == 2 * 7, f"Expected 14 LoRALinear modules, got {len(lora_layers)}"
    for m in lora_layers:
        assert m.base_layer.weight.grad is None, "Base weight should be frozen"
        assert m.lora_A.grad is not None, "Missing gradient on lora_A"
        assert m.lora_B.grad is not None and m.lora_B.grad.abs().sum() > 0, "Missing gradient on lora_B"

    trainable, total, pct = count_parameters(model)
    print(f"LoRA test passed ({trainable}/{total} trainable, {pct:.2f}%)")


if __name__ == "__main__":
    test_lora()
