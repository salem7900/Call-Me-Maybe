from llm_sdk import Small_LLM_Model


SPECIAL_START = 151643
VOCAB_SIZE = 151936


def build_id_to_text(model: Small_LLM_Model, size: int) -> list[str]:
    """Return the real text of each token id."""
    return [model.decode([i]) for i in range(size)]


def build_char_to_id(
    texts: list[str],
    special_start: int = SPECIAL_START,
) -> dict[str, int]:
    """Return the token IDs for single-character tokens."""
    return {texts[i]: i for i in range(special_start) if len(texts[i]) == 1}
