from .airllm_base import AirLLMBaseModel


class AirLLMMuseGlimmer(AirLLMBaseModel):
    """Stream the native Transformers Muse Glimmer decoder for text-only inference."""

    def __init__(self, *args, **kwargs):
        kwargs['load_resident'] = False
        super().__init__(*args, **kwargs)
        self.model.model.register_forward_pre_hook(self._reject_media, with_kwargs=True)
        self.model.model.vision_tower.register_forward_pre_hook(self._reject_vision)

    @staticmethod
    def _reject_media(module, args, kwargs):
        if any(kwargs.get(key) is not None for key in (
            'pixel_values', 'pixel_values_videos', 'image_grid_thw', 'video_grid_thw',
            'mm_encoder_outputs',
        )):
            raise ValueError('WayraLLM Muse Glimmer supports text inputs only.')

    @staticmethod
    def _reject_vision(module, args):
        raise ValueError('WayraLLM Muse Glimmer supports text inputs only.')

    def set_layer_names_dict(self):
        self.layer_names_dict = {
            'embed': 'model.language_model.embed_tokens',
            'layer_prefix': 'model.language_model.layers',
            'norm': 'model.language_model.norm',
            'lm_head': 'lm_head',
        }
