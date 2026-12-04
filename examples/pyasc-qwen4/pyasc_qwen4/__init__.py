"""vLLM plugin discovery must also work in the driver before NPU initialization."""


def register():
    import os

    from transformers import AutoConfig, CONFIG_MAPPING
    from vllm import ModelRegistry
    from vllm.model_executor.models.config import MODELS_CONFIG_MAP

    if "qwen4_moe" not in CONFIG_MAPPING:
        from .vllm_config import Qwen4CheckpointConfig
        AutoConfig.register("qwen4_moe", Qwen4CheckpointConfig)

    # The official checkpoint and the upstream Ascend implementation use different
    # architecture names. Never overwrite the platform's Qwen4Exp registration.
    arch = "Qwen4MoeForConditionalGeneration"
    upstream = "Qwen4ExpForConditionalGeneration"
    MODELS_CONFIG_MAP[arch] = MODELS_CONFIG_MAP[upstream]
    backend = os.environ.get("PYASC_QWEN4_BACKEND", "pyasc")
    choices = {
        "native": "pyasc_qwen4.checkpoint_model:Qwen4CheckpointForConditionalGeneration",
        "pyasc": "pyasc_qwen4.vllm_model:PyAscQwen4ForConditionalGeneration",
    }
    if backend not in choices:
        raise ValueError("PYASC_QWEN4_BACKEND must be native or pyasc")
    ModelRegistry.register_model(arch, choices[backend])
