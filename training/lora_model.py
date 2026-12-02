"""Parameter-efficient model adaptation using PEFT."""

import torch

from peft import (
    LoraConfig,
    TaskType,
    get_peft_model,
)

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
)


def load_lora_model(config):

    model_settings = config["model"]

    training_settings = config["training"]

    lora_settings = training_settings["lora"]

    model_name = model_settings["name"]

    revision = model_settings.get(
        "revision",
        "main",
    )

    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        revision=revision,
        trust_remote_code=False,
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    tokenizer.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        revision=revision,
        torch_dtype=torch.float32,
        trust_remote_code=False,
        low_cpu_mem_usage=True,
    )

    resolved_revision = getattr(
        model.config,
        "_commit_hash",
        None,
    ) or revision

    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=lora_settings["rank"],
        lora_alpha=lora_settings["alpha"],
        lora_dropout=lora_settings["dropout"],
        target_modules=lora_settings[
            "target_modules"
        ],
        bias="none",
    )

    model = get_peft_model(
        model,
        lora_config,
    )

    model.config.use_cache = False

    model.print_trainable_parameters()

    return model, tokenizer, resolved_revision


def parameter_statistics(model):

    total = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    trainable = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    return {
        "total_parameters": total,
        "trainable_parameters": trainable,
        "frozen_parameters": total - trainable,
        "trainable_percentage": (
            100 * trainable / total
            if total else 0.0
        ),
    }
