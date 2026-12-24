from sys import platform

is_on_mac_os = False

if platform == "darwin":
    is_on_mac_os = True

# Classes are loaded on first use, so that programs which need only part of the package (such as the Muse server) do not
# load torch and transformers.
if is_on_mac_os:
    _CORE = {"AirLLMLlamaMlx": ".airllm_llama_mlx", "AutoModel": ".auto_model"}
    _FAMILIES = {}
else:
    _CORE = {
        "AirLLMBaseModel": ".airllm_base",
        "AutoModel": ".auto_model",
        "split_and_save_layers": ".utils",
        "NotEnoughSpaceException": ".utils",
    }
    # Dedicated subclasses for a handful of custom-architecture models. Some need optional extras (e.g. the Baichuan
    # tokenizer needs `sentencepiece`); a missing one affects only that family.
    _FAMILIES = {
        "AirLLMLlama2": ".airllm",
        "AirLLMChatGLM": ".airllm_chatglm",
        "AirLLMQWen": ".airllm_qwen",
        "AirLLMQWen2": ".airllm_qwen2",
        "AirLLMBaichuan": ".airllm_baichuan",
        "AirLLMInternLM": ".airllm_internlm",
        "AirLLMMistral": ".airllm_mistral",
        "AirLLMMixtral": ".airllm_mixtral",
        "AirLLMKimiK3": ".airllm_kimi_k3",
        "AirLLMPhiMoE": ".airllm_phimoe",
        "AirLLMOlmoe": ".airllm_olmoe",
        "AirLLMQwen3_5": ".airllm_qwen3_5",
        "AirLLMMuseGlimmer": ".airllm_muse_glimmer",
        "AirLLMQwen4Exp": ".airllm_qwen4_exp",
        "AirLLMLoRA": ".airllm_lora",
        "AirLLMLoRAQwen4Exp": ".airllm_lora",
    }


def __getattr__(name):
    from importlib import import_module
    from importlib.util import find_spec

    if name == "__all__":       # `from airllm import *`: every class that can be loaded here
        value = [n for n in (*_CORE, *_FAMILIES) if hasattr(import_module(__name__), n)]
    elif name in _CORE:
        value = getattr(import_module(_CORE[name], __name__), name)
    elif name in _FAMILIES:
        try:
            value = getattr(import_module(_FAMILIES[name], __name__), name)
        except Exception as e:  # noqa: BLE001 - optional family
            import warnings

            warnings.warn(f"airllm: optional model class {name} is unavailable ({e}). "
                          f"This only affects that specific model family; the generic streaming path still works.")
            raise AttributeError(f"airllm.{name} is unavailable: {e}") from e
    elif not name.startswith("_") and find_spec(f"{__name__}.{name}"):
        try:
            value = import_module(f"{__name__}.{name}")     # e.g. airllm.utils after a plain `import airllm`
        except ImportError as e:
            raise AttributeError(f"airllm.{name} is unavailable: {e}") from e
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = value
    return value


def __dir__():
    return sorted({*globals(), *_CORE, *_FAMILIES})
