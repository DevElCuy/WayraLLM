import pytest
import torch
import transformers

from airllm.airllm_muse_glimmer import AirLLMMuseGlimmer
from airllm.auto_model import AutoModel


def test_muse_glimmer_streamed_text(tmp_path, monkeypatch):
    config_class = getattr(transformers, 'MuseGlimmerConfig', None)
    if config_class is None:
        pytest.skip('Transformers build lacks Muse Glimmer')
    torch.manual_seed(123)
    config = config_class(
        text_config=dict(vocab_size=64, hidden_size=32, intermediate_size=64,
                         head_dim=8, num_attention_heads=4, num_key_value_heads=2,
                         num_hidden_layers=4, sliding_window=4, bos_token_id=1,
                         eos_token_id=2, max_position_embeddings=64),
        vision_config=dict(hidden_size=32, num_hidden_layers=4, num_attention_heads=4,
                           intermediate_size=64, pos_emb_height=4, pos_emb_width=4),
        image_token_id=62, video_token_id=63, out_hidden_size=128, projector_hidden_size=32,
    )
    reference = transformers.MuseGlimmerForConditionalGeneration(config).eval()
    reference.save_pretrained(tmp_path, max_shard_size='25KB')
    monkeypatch.setattr(AirLLMMuseGlimmer, 'get_tokenizer', lambda *a, **kw: None)
    model = AutoModel.from_pretrained(str(tmp_path), device='cpu', dtype=torch.float32,
                                      prefetching=False, clean_memory_per_layer=False)
    assert isinstance(model, AirLLMMuseGlimmer)
    assert all(p.is_meta for p in model.model.model.vision_tower.parameters())
    ids = torch.tensor([[1, 4, 5, 6, 7, 8]])
    with torch.inference_mode():
        ref = reference(ids, use_cache=True)
        got = model(ids, use_cache=True)
        assert torch.isfinite(got.logits).all()
        torch.testing.assert_close(got.logits, ref.logits, atol=1e-5, rtol=1e-5)
        next_id = torch.tensor([[9]])
        cached = model(next_id, past_key_values=got.past_key_values, use_cache=True)
        full = reference(torch.cat([ids, next_id], dim=1), use_cache=False)
        torch.testing.assert_close(cached.logits[:, -1], full.logits[:, -1], atol=1e-5, rtol=1e-5)
        with pytest.raises(ValueError, match='text inputs only'):
            model(ids, pixel_values=torch.empty(1))
