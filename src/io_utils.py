import json
from pathlib import Path
from typing import Any

import pydantic

from .models import FunctionDefinition, OutputDefinition, PromptDefinition


class InputError(Exception):
    """Raised when an input file cannot be read, parsed, or validated."""


def _read_json(path: str | Path) -> Any:
    """Read and parse a UTF-8 encoded JSON file.

    Args:
        path: Path to the JSON file to read.

    Returns:
        The parsed JSON data as a Python object.

    Raises:
        InputError: If the file cannot be opened, decoded as UTF-8, or
            parsed as valid JSON.
    """

    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except FileNotFoundError as e:
        raise InputError(f"File not found in path: {path}") from e
    except PermissionError as e:
        raise InputError(f"Permission denied for file: {path}") from e
    except UnicodeDecodeError as e:
        raise InputError(f"File is not valid UTF-8: {path}") from e
    except IsADirectoryError as e:
        raise InputError(f"Path is a directory: {path}") from e
    except OSError as e:
        raise InputError(f"OS error while reading {path}: {e}") from e
    except json.JSONDecodeError as e:
        raise InputError(
            f"Invalid JSON file {path} at line {e.lineno}: {e.msg}") from e

    return data


def load_functions(path: str | Path) -> list[FunctionDefinition]:
    """Load and validate function definitions from a JSON file.

    Args:
        path: Path to the JSON file containing an array of function objects.

    Returns:
        A list of validated FunctionDefinition instances.

    Raises:
        InputError: If the JSON root is not a non-empty list, an item fails
            Pydantic validation, or duplicate function names are found.
    """

    data = _read_json(path)
    if not isinstance(data, list):
        raise InputError(f"Invalid JSON file {path}: expected a JSON array")
    if not data:
        raise InputError(f"Invalid JSON file {path}: no functions found")

    funcs: list[FunctionDefinition] = []
    names: set[str] = set()
    dups: set[str] = set()
    for n, item in enumerate(data):
        try:
            fn = FunctionDefinition.model_validate(item)
        except pydantic.ValidationError as e:
            raise InputError(
                f"Invalid function definition in {path}: element {n} - {e}"
            ) from e
        if fn.name in names:
            dups.add(fn.name)
        else:
            names.add(fn.name)
        funcs.append(fn)
    if dups:
        raise InputError(
            f"Invalid JSON file {path} - Duplicate "
            f"functions names: {', '.join(sorted(dups))}"
        )
    if not funcs:
        raise InputError(f"Invalid JSON file {path}: no functions found")
    return funcs


def load_prompts(path: str | Path) -> list[PromptDefinition]:
    """Load and validate prompt definitions from a JSON file.

    Args:
        path: Path to the JSON file containing an array of prompt objects.

    Returns:
        A list of validated PromptDefinition instances.

    Raises:
        InputError: If the JSON root is not a non-empty list or an item
            fails Pydantic validation.
    """

    data = _read_json(path)
    if not isinstance(data, list):
        raise InputError(f"Invalid JSON file {path}: expected a JSON array")
    if not data:
        raise InputError(f"Invalid JSON file {path}: no prompts found")

    prompts: list[PromptDefinition] = []
    for n, item in enumerate(data):
        try:
            pr = PromptDefinition.model_validate(item)
        except pydantic.ValidationError as e:
            raise InputError(
                f"Invalid prompt definition in {path}: element {n} - {e}"
            ) from e
        prompts.append(pr)
    return prompts


def write_output(
    path: str | Path, calls: list[OutputDefinition]
) -> None:
    """Serialize function calls and write them to a JSON file.

    Args:
        path: Destination path for the output JSON file.
        calls: List of OutputDefinition instances to serialize.

    Raises:
        InputError: If serialization fails or the output file cannot be
            created or written.
    """

    out = Path(path)
    payload = [item.model_dump(mode="json") for item in calls]

    try:
        output = json.dumps(payload, indent=2, ensure_ascii=False)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            f.write(output + "\n")

    except (OSError, TypeError, ValueError) as e:
        raise InputError(f"Can't write output file {out}: {e}") from e
