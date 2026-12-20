"""
End-to-end PyTorch/Transformers/PEFT smoke tests for Suites 2, 3, and 5
using an in-memory tiny Qwen3/Qwen2 CausalLM (zero network download, ~2 sec runtime).
Catches autograd inplace errors, PEFT dual-LoRA issues, causal-mask mismatches, and
transformers 5.x signature changes before running on Colab/Kaggle GPUs.
"""

import inspect
import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
peft = pytest.importorskip("peft")


def _make_tiny_qwen():
    if hasattr(transformers, "Qwen3Config") and hasattr(transformers, "Qwen3ForCausalLM"):
        cfg = transformers.Qwen3Config(
            vocab_size=256,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=256,
        )
        return transformers.Qwen3ForCausalLM(cfg)
    cfg = transformers.Qwen2Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
    )
    return transformers.Qwen2ForCausalLM(cfg)


def test_suite2_dual_lora_pivot_nrem_rem_autograd_clean():
    """Reproduces the exact Suite 2 Arm 4/5 forward+backward+PIVOT+NREM+REM+wipe flow."""
    torch.manual_seed(42)
    base = _make_tiny_qwen()
    cfg_s = peft.LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM")
    cfg_f = peft.LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM")
    m = peft.get_peft_model(base, cfg_s, adapter_name="slow")
    m.add_adapter("fast", cfg_f)

    opt_fast = torch.optim.AdamW([p for n, p in m.named_parameters() if ".fast." in n], lr=1e-3)
    opt_slow = torch.optim.AdamW([p for n, p in m.named_parameters() if ".slow." in n], lr=1e-3)

    ids = torch.randint(1, 200, (1, 12))
    amask = torch.ones_like(ids)
    amask[:, :3] = 0  # Efference-Copy prefix mask
    labels = ids.clone()
    labels[:, :6] = -100

    # Wake + post-step Schmitt PIVOT inplace scale_adapter (MUST NOT trigger autograd version error!)
    m.train()
    m.set_adapter("fast")
    for step in range(4):
        out = m(input_ids=ids, attention_mask=amask, labels=labels)
        opt_fast.zero_grad()
        out.loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt_fast.step()
        if step == 1:
            with torch.no_grad():
                for n, p in m.named_parameters():
                    if ".fast." in n:
                        p.mul_(0.80)

    # NREM slow consolidation + full fast zero-wipe
    m.set_adapter("slow")
    out_nrem = m(input_ids=ids, attention_mask=amask, labels=labels)
    opt_slow.zero_grad()
    out_nrem.loss.backward()
    opt_slow.step()

    with torch.no_grad():
        for n, p in m.named_parameters():
            if ".fast." in n:
                p.zero_()

    # REM dream generate + slow update
    m.eval()
    with torch.no_grad():
        gen = m.generate(input_ids=ids[:, :6], max_new_tokens=3, do_sample=True, temperature=0.9, pad_token_id=0)
    assert gen.shape[1] >= 7
    m.train()
    out_rem = m(input_ids=gen, labels=gen)
    opt_slow.zero_grad()
    out_rem.loss.backward()
    opt_slow.step()


def test_suite3_looped_core_layer_causal_mask_and_r_loc():
    """Reproduces Suite 3's exact middle-layer recurrent looping with rotary_emb & 4D causal_mask."""
    torch.manual_seed(42)
    m = _make_tiny_qwen()
    m.eval()
    inp_ids = torch.randint(1, 200, (1, 10))
    layers = m.model.layers
    mid = len(layers) // 2
    core_layer = layers[mid]
    layer_params = inspect.signature(core_layer.forward).parameters

    with torch.no_grad():
        out = m(input_ids=inp_ids, output_hidden_states=True)
        h = out.hidden_states[mid].clone()
        seq_len = h.shape[1]
        pos_ids = torch.arange(seq_len).unsqueeze(0)
        pos_emb = m.model.rotary_emb(h, pos_ids) if hasattr(m.model, "rotary_emb") else None
        causal_mask = torch.triu(
            torch.full((1, 1, seq_len, seq_len), torch.finfo(h.dtype).min, dtype=h.dtype),
            diagonal=1,
        )
        traj = [h[0, -1, :].float().numpy()]
        for _ in range(4):
            kwargs = {}
            if "position_ids" in layer_params:
                kwargs["position_ids"] = pos_ids
            if "position_embeddings" in layer_params and pos_emb is not None:
                kwargs["position_embeddings"] = pos_emb
            if "attention_mask" in layer_params:
                kwargs["attention_mask"] = causal_mask
            layer_out = core_layer(h, **kwargs)
            h_next = layer_out[0] if isinstance(layer_out, tuple) else layer_out
            h = 0.85 * h + 0.15 * h_next
            traj.append(h[0, -1, :].float().numpy())
        logits = m.lm_head(m.model.norm(h))[0, -1, :]
    assert len(traj) == 5
    assert logits.shape[0] == 256
    assert np.all(np.isfinite(np.stack(traj)))


def test_suite5_lora_sft_generate_and_disable_adapter():
    """Reproduces Suite 5's Sleeper-LoRA SFT, greedy distillation generate, and disable_adapter Gate #8."""
    torch.manual_seed(42)
    base = _make_tiny_qwen()
    cfg = peft.LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM")
    m = peft.get_peft_model(base, cfg)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    ids = torch.randint(1, 200, (1, 10))
    labels = ids.clone()
    labels[:, :5] = -100

    m.train()
    opt.zero_grad()
    m(input_ids=ids, labels=labels).loss.backward()
    opt.step()

    m.eval()
    with torch.no_grad():
        gen = m.generate(input_ids=ids[:, :5], max_new_tokens=4, do_sample=False, pad_token_id=0)
        assert gen.shape[1] >= 6
        with m.disable_adapter():
            logits = m(input_ids=ids).logits[0, -1, :]
            assert logits.shape[0] == 256
