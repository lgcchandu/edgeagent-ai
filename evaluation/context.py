"""Tokenizer-aware context-window validation."""

from dataclasses import asdict, dataclass


class ContextBudgetError(ValueError):
    """Raised when a request exceeds its context budget."""


@dataclass(frozen=True)
class ContextUsage:

    input_tokens: int
    max_input_tokens: int
    requested_output_tokens: int
    permitted_output_tokens: int
    model_context_limit: int | None

    def to_dict(self):
        return asdict(self)


def measure_context(
    tokenizer,
    messages,
    max_input_tokens,
    requested_output_tokens,
    model_context_limit=None,
):

    if max_input_tokens < 1:
        raise ValueError("Invalid input token limit.")

    if requested_output_tokens < 1:
        raise ValueError("Invalid output token limit.")

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    tokens = tokenizer.encode(
        prompt,
        add_special_tokens=False,
    )

    input_count = len(tokens)

    if input_count > max_input_tokens:

        raise ContextBudgetError(
            f"Input contains {input_count} tokens; "
            f"limit is {max_input_tokens}."
        )

    permitted_output = requested_output_tokens

    if model_context_limit is not None:

        remaining = (
            model_context_limit - input_count
        )

        if remaining < 1:

            raise ContextBudgetError(
                "No context capacity remains."
            )

        permitted_output = min(
            requested_output_tokens,
            remaining,
        )

    return ContextUsage(
        input_tokens=input_count,
        max_input_tokens=max_input_tokens,
        requested_output_tokens=requested_output_tokens,
        permitted_output_tokens=permitted_output,
        model_context_limit=model_context_limit,
    )


def fit_optional_context(
    tokenizer,
    system_prompt,
    required_prompt,
    optional_sections,
    max_input_tokens,
    requested_output_tokens,
    model_context_limit=None,
):

    def messages_for(text):

        return [
            {
                "role": "system",
                "content": system_prompt,
            },
            {
                "role": "user",
                "content": text,
            },
        ]

    selected = []
    omitted = []

    measure_context(
        tokenizer,
        messages_for(required_prompt),
        max_input_tokens,
        requested_output_tokens,
        model_context_limit,
    )

    current = required_prompt

    for name, content in optional_sections:

        candidate = (
            current
            + f"\n\n[{name}]\n"
            + content
        )

        try:

            measure_context(
                tokenizer,
                messages_for(candidate),
                max_input_tokens,
                requested_output_tokens,
                model_context_limit,
            )

        except ContextBudgetError:

            omitted.append(name)

        else:

            current = candidate
            selected.append(name)

    return {
        "prompt": current,
        "included_sections": selected,
        "omitted_sections": omitted,
    }
