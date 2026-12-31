import numpy as np

NUMBER_CHARS = set("0123456789.-")
NUMBERS = set("0123456789")
TERMS = set(",}")


def allowed_number_ids(texts: list[str], special_start: int) -> list[int]:
    """Return ids of tokens made only of digit, '.' or '-' characters."""
    allowed: list[int] = []
    for token_id, text in enumerate(texts):
        if token_id >= special_start:
            continue
        if text != "" and all(c in NUMBER_CHARS for c in text):
            allowed.append(token_id)
    return allowed


def allowed_for_number(text_so_far: str) -> set[str]:
    """Return the characters allowed after the number written so far."""
    t = text_so_far
    chars = set(NUMBERS)
    if t == "":
        chars.add("-")
        return chars
    if t == "-":
        return chars
    if t[-1] == ".":
        return chars
    chars.update(TERMS)
    if "." not in t:
        chars.add(".")
    return chars


def number_mask(
    text_so_far: str,
    char_to_id: dict[str, int],
    size: int,
) -> np.ndarray:
    """Build a logits mask allowing only valid next number characters."""
    mask = np.full(size, -np.inf)
    for c in allowed_for_number(text_so_far):
        mask[char_to_id[c]] = 0
    return mask


def string_mask(
    texts: list[str],
    special_start: int,
    size: int,
) -> np.ndarray:
    """Build the fixed mask used while generating a JSON string."""
    mask = np.full(size, -np.inf)
    for token_id in range(special_start):
        text = texts[token_id]
        if text == "":
            continue
        if text == '"':
            mask[token_id] = 0
        elif all(c.isprintable() and c not in '"\\\ufffd' for c in text):
            # c not in '"\\\ufffd' controlla che c non sia " \\ o ``)
            mask[token_id] = 0
    return mask


def name_candidates(
    texts: list[str],
    names: list[str],
    special_start: int,
) -> list[int]:
    """Return ids of tokens whose text appears inside some function name."""
    return [
        i
        for i in range(special_start)
        if texts[i] != "" and any(texts[i] in n for n in names)
    ]


def allowed_name_ids(
    text: str,
    names: list[str],
    texts: list[str],
    candidates: list[int],
    quote_id: int,
) -> list[int]:
    """Return ids allowed after the function name written so far."""
    allowed = [
        i for i in candidates
        if any(n.startswith(text + texts[i]) for n in names)
    ]
    if text in names:
        allowed.append(quote_id)
    return allowed
