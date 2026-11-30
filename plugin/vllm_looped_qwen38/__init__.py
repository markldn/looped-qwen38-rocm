"""vLLM general plugin registering Looped Qwen3.8-27B architectures."""
from __future__ import annotations


def register() -> None:
    """Register Looped Qwen3.8-27B (`qwen3_5`) and Looped Qwen3.8-Flash-Next
    (`qwen4_exp`) architectures using lazy string imports so parent processes
    never initialize CUDA early.
    """
    import importlib.util
    from vllm import ModelRegistry

    ModelRegistry.register_model(
        "LoopedQwen3_5ForCausalLM",
        "vllm_looped_qwen38.modeling_looped_qwen3_5:LoopedQwen3_5ForCausalLM",
    )
    ModelRegistry.register_model(
        "LoopedQwen3_5ForConditionalGeneration",
        "vllm_looped_qwen38.modeling_looped_qwen3_5:LoopedQwen3_5ForConditionalGeneration",
    )
    import sys
    try:
        has_qwen4 = (
            "vllm.model_executor.models.qwen4_exp" in sys.modules
            or importlib.util.find_spec("vllm.model_executor.models.qwen4_exp") is not None
        )
    except (ModuleNotFoundError, ValueError):
        has_qwen4 = "vllm.model_executor.models.qwen4_exp" in sys.modules
    if has_qwen4:
        ModelRegistry.register_model(
            "LoopedQwen4ExpForCausalLM",
            "vllm_looped_qwen38.modeling_looped_qwen4_exp:LoopedQwen4ExpForCausalLM",
        )
        ModelRegistry.register_model(
            "LoopedQwen4ExpForConditionalGeneration",
            "vllm_looped_qwen38.modeling_looped_qwen4_exp:LoopedQwen4ExpForConditionalGeneration",
        )
