from .models import FunctionDefinition, OutputDefinition

TYPE_MAP: dict[str, type] = {
    "string": str,
    "integer": int,
    "number": float,
    "boolean": bool,
}


class CallError(Exception):
    """Exception raised when a function call output fails schema validation."""


def validate_call(
    functions: list[FunctionDefinition],
    output: OutputDefinition
) -> None:
    """Validate a function call output against its corresponding schema.

    Checks that the target function exists, all required parameters are present
    without unexpected extras, and each parameter value strictly matches its
    expected Python type.

    Args:
        functions: Available function definitions containing expected parameter
            names and type specifications.
        output: Function call output to validate.

    Raises:
        CallError: If the function name is unknown, parameters are missing or
            unexpected, or a parameter value does not match its expected type.
    """

    func = next((f for f in functions if f.name == output.name), None)
    if func is None:
        raise CallError(f"Invalid function in output: {output.name}")

    schema_keys = set(func.parameters)
    output_keys = set(output.parameters)

    missing = schema_keys - output_keys
    extra = output_keys - schema_keys

    if missing:
        raise CallError(f"Missing parameters: {sorted(missing)}")
    if extra:
        raise CallError(f"Too many parameters: {sorted(extra)}")

    for param_name, param_value in output.parameters.items():
        expected = TYPE_MAP[func.parameters[param_name].type]
        if type(param_value) is not expected:
            raise CallError(
                f"Invalid parameter '{param_name}' in '{output.name}': "
                f"expected {expected.__name__}, "
                f"got {type(param_value).__name__}"
            )
