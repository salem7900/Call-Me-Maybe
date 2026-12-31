import numpy as np

from llm_sdk import Small_LLM_Model

from .constraints import TERMS, number_mask, allowed_name_ids


def _to_float(text: str) -> float:
    """Convert a possibly incomplete number string to float."""
    cleaned = text.rstrip(".-")
    try:
        return float(cleaned)
    except ValueError:
        return 0.0


def generate_number(
    model: Small_LLM_Model,
    ids: list[int],
    char_to_id: dict[str, int],
    id_to_char: dict[int, str],
    size: int,
    max_chars: int = 20,
) -> tuple[float, list[int]]:
    """Generate a JSON number token by token using constrained decoding.

    At each step the model's logits are masked so that only characters
    that keep the number valid can be chosen. Generation stops when the
    model picks a terminator (',' or '}'), which is not consumed, or when
    max_chars is reached. If the text is incomplete at that point (for
    example "40." or "-"), trailing '.' and '-' are stripped, and 0.0 is
    returned if nothing valid remains.

    Args:
        model: The LLM used to compute the logits.
        ids: Token ids of the current context (prompt plus the fixed JSON
            prefix, e.g. '{"a": '). The list is copied, not modified.
        char_to_id: Maps each allowed single character to its token id.
        id_to_char: Maps a token id back to its character.
        size: Length of the logits vector (e.g. 151936).
        max_chars: Maximum number of characters to generate.

    Returns:
        A tuple (value, updated_ids), where value is the generated number
        as a float and updated_ids is the context extended with the
        generated digits, ready for the next fixed JSON chunk.
    """
    text = ""
    ids = list(ids)
    for _ in range(max_chars):
        logits = np.array(model.get_logits_from_input_ids(ids))
        mask = number_mask(text, char_to_id, size)
        next_id = int(np.argmax(logits + mask))
        char = id_to_char[next_id]
        if char in TERMS:
            break
        text += char
        ids.append(next_id)
    return _to_float(text), ids


def generate_string(
    model: Small_LLM_Model,
    ids: list[int],
    texts: list[str],
    mask: np.ndarray,
    quote_id: int,
    max_tokens: int = 100,
) -> tuple[str, list[int]]:
    """Generate a JSON string token by token using constrained decoding.

    The fixed mask only allows tokens that are safe inside a JSON string
    (no unescaped quotes, backslashes, control characters or partial
    UTF-8 bytes). Generation stops when the model picks the closing
    quote or when max_tokens is reached.

    Args:
        model: The LLM used to compute the logits.
        ids: Token ids of the current context (prompt plus the fixed JSON
            prefix, e.g. '{"s": '). The list is copied, not modified.
        texts: Maps each token id to its text.
        mask: Mask with all the allowed tokens for a string.
        quote_id: Token id of the closing quote '"'.
        max_tokens (int, optional): Max number of tokens to generate.
        Defaults to 100.

    Returns:
        A tuple (value, updated_ids), where value is the generated string
        (without quotes) and updated_ids is the context extended with the
        generated tokens, ready for the next fixed JSON chunk.
    """
    text = ""
    ids = list(ids)
    for _ in range(max_tokens):
        logits = np.array(model.get_logits_from_input_ids(ids))
        next_id = int(np.argmax(logits + mask))
        if next_id == quote_id:
            break
        text += texts[next_id]
        ids.append(next_id)
    return text, ids


def generate_function_name(
    model: Small_LLM_Model,
    ids: list[int],
    texts: list[str],
    names: list[str],
    candidates: list[int],
    quote_id: int,
    size: int,
) -> tuple[str, list[int]]:
    """Generate a valid function name token by token using dynamic masking.

     At each step, only tokens that keep the generated prefix consistent with
    at least one allowed function name (or close the string if a complete
    name has been formed) are permitted. Generation stops when the model
    picks the closing quote.
    """
    text = ""
    ids = list(ids)
    max_steps = max(len(n) for n in names) + 1
    for _ in range(max_steps):
        allowed = allowed_name_ids(text, names, texts, candidates, quote_id)
        mask = np.full(size, -np.inf)
        mask[allowed] = 0
        logits = np.array(model.get_logits_from_input_ids(ids))
        if not allowed:
            raise ValueError(f"no valid token after {text!r}")
        next_id = int(np.argmax(logits + mask))
        if next_id == quote_id:
            break
        text += texts[next_id]
        ids.append(next_id)
    else:
        raise ValueError("function name did not terminate")
    return text, ids
