import torch
from transformers import (
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoModelForMultimodalLM,
    AutoProcessor,
    Qwen3VLForConditionalGeneration,
)
import os

def resolve_device_strategy(backend: str, device_strategy: str):
    if device_strategy != "smart":
        return device_strategy
    backend_lower = backend.lower()
    if "qwen3-235b" in backend_lower:
        return "model_parallel"
    return "single"

def load_model_and_processor(
    model_name: str,
    cache_dir: str,
    attn_impl: str,
    device_strategy: str,
    max_memory_per_gpu_gib: int | None = None,
    single_device_index: int = 0,
):
    n_gpus = torch.cuda.device_count()
    assert n_gpus >= 1, "No CUDA device found"

    # backend = pick_backend(model_name)
    resolved_device_strategy = resolve_device_strategy(model_name, device_strategy)
    use_device_map = resolved_device_strategy == "model_parallel"
    model_kwargs = {
        "attn_implementation": attn_impl,
    }
    if cache_dir is not None:
        model_kwargs["cache_dir"] = cache_dir
    if use_device_map:
        model_kwargs["device_map"] = "auto"
        if max_memory_per_gpu_gib is not None:
            model_kwargs["max_memory"] = {
                gpu_id: f"{max_memory_per_gpu_gib}GiB" for gpu_id in range(n_gpus)
            }

    model_name_lower = model_name.lower()
    if "qwen3.8-2.4t-a95b" in model_name_lower:
        raise ValueError("Qwen3.8-2.4T-A95B is no longer supported")
    if "qwen3.8" in model_name_lower:
        model = AutoModelForMultimodalLM.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16,
            **model_kwargs,
        )
    elif any(version in model_name_lower for version in ("qwen3.5", "qwen3.6")):
        model = AutoModelForImageTextToText.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16,
            **model_kwargs,
        )
    elif "gemma-4" in model_name_lower or "gemma4" in model_name_lower:
        model = AutoModelForMultimodalLM.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16,
            **model_kwargs,
        )
    elif "gemma" in model_name_lower:
        model_kwargs["attn_implementation"] = "eager"
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
            **model_kwargs,
        )
    else:
        ModelCls = Qwen3VLForConditionalGeneration
        model = ModelCls.from_pretrained(
            model_name,
            torch_dtype="auto",
            **model_kwargs,
        )

    model.eval()
    if resolved_device_strategy == "single":
        if not 0 <= single_device_index < n_gpus:
            raise ValueError(
                f"single_device_index must be between 0 and {n_gpus - 1}, "
                f"got {single_device_index}"
            )
        main_device = torch.device(f"cuda:{single_device_index}")
        model.to(main_device)
    else:
        try:
            main_device = next(model.parameters()).device
        except StopIteration:
            main_device = torch.device("cuda:0")

    processor_kwargs = {"cache_dir": cache_dir}
    vision_config = getattr(model.config, "vision_config", None)
    if vision_config is not None and "qwen" in model_name_lower:
        patch_size = int(getattr(vision_config, "patch_size", 14))
        merge_size = int(getattr(vision_config, "spatial_merge_size", 2))
        target_side = 16 * patch_size * merge_size
        processor_kwargs.update(
            min_pixels=target_side * target_side,
            max_pixels=target_side * target_side,
        )

    # processor = AutoProcessor.from_pretrained(model_name, cache_dir=cache_dir)
    processor = AutoProcessor.from_pretrained(model_name, **processor_kwargs)
    # processor = AutoProcessor.from_pretrained(model_name, cache_dir=cache_dir,trust_remote_code=True)

    tokenizer = processor.tokenizer
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    if tokenizer.pad_token_id is not None:
        model.config.pad_token_id = tokenizer.pad_token_id
        if hasattr(model, "generation_config") and model.generation_config is not None:
            model.generation_config.pad_token_id = tokenizer.pad_token_id

    print("Loaded model:", model_name)
    print("Model class:", model.__class__.__name__)
    print("Visible GPUs:", n_gpus, "CUDA_VISIBLE_DEVICES =", os.environ.get("CUDA_VISIBLE_DEVICES"))
    print("device_strategy:", resolved_device_strategy)
    print("attn_implementation:", attn_impl)
    # print("max_memory:", max_memory)
    print("main_device:", main_device)
    if hasattr(model, "hf_device_map"):
        # helpful to confirm sharding
        print("hf_device_map keys (sample):", list(model.hf_device_map.items())[:5])

    return model, processor, main_device
