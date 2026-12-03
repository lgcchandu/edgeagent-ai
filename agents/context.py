"""Context-window management for language model agents."""

from dataclasses import asdict, dataclass


class ContextBudgetError(ValueError):
    """Raised when a prompt exceeds the context budget."""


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

    if max_input_tokens <= 0:
        raise ValueError(
            "Input token limit must be positive."
        )

    if requested_output_tokens <= 0:
        raise ValueError(
            "Output token limit must be positive."
        )

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    input_tokens = len(
        tokenizer.encode(
            prompt,
            add_special_tokens=False,
        )
    )

    if input_tokens > max_input_tokens:

        raise ContextBudgetError(
            f"Input contains {input_tokens} tokens, "
            f"exceeding limit {max_input_tokens}."
        )

    permitted_output_tokens = (
        requested_output_tokens
    )

    if model_context_limit is not None:

        remaining = (
            model_context_limit - input_tokens
        )

        if remaining <= 0:

            raise ContextBudgetError(
                "No context capacity remains "
                "for generation."
            )

        permitted_output_tokens = min(
            requested_output_tokens,
            remaining,
        )

    return ContextUsage(
        input_tokens=input_tokens,
        max_input_tokens=max_input_tokens,
        requested_output_tokens=(
            requested_output_tokens
        ),
        permitted_output_tokens=(
            permitted_output_tokens
        ),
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

    def check(prompt):

        return measure_context(
            tokenizer=tokenizer,
            messages=[
                {
                    "role": "system",
                    "content": system_prompt,
                },
                {
                    "role": "user",
                    "content": prompt,
                },
            ],
            max_input_tokens=max_input_tokens,
            requested_output_tokens=(
                requested_output_tokens
            ),
            model_context_limit=(
                model_context_limit
            ),
        )

    prompt = required_prompt

    included_sections = []
    omitted_sections = []

    check(prompt)

    sections = (
        optional_sections.items()
        if isinstance(optional_sections, dict)
        else optional_sections
    )

    for name, content in sections:

        candidate = (
            prompt
            + "\n\n"
            + f"[{name}]\n{content}"
        )

        try:

            check(candidate)

        except ContextBudgetError:

            omitted_sections.append(name)

            continue

        prompt = candidate

        included_sections.append(name)

    return {
        "prompt": prompt,
        "included_sections": included_sections,
        "omitted_sections": omitted_sections,
    }
