from typing import Literal, Union

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictFloat,
    StrictInt,
    StrictStr,
)

AllowedTypes = Literal["string", "number", "integer", "boolean"]

AllowedValues = Union[StrictStr, StrictInt, StrictFloat, StrictBool]


class TypeSpec(BaseModel):
    """Manages JSON types."""

    type: AllowedTypes


class FunctionDefinition(BaseModel):
    """Pydantic class representing a callable function loaded from JSON."""

    name: str = Field(min_length=3)
    description: str
    parameters: dict[str, TypeSpec]
    returns: TypeSpec


class PromptDefinition(BaseModel):
    """Pydantic class representing an input prompt."""

    prompt: str = Field(min_length=1)


class OutputDefinition(BaseModel):
    """Pydantic class representing the expected function call output."""

    model_config = ConfigDict(extra="forbid")

    prompt: str = Field(min_length=1)
    name: str = Field(min_length=3)
    parameters: dict[str, AllowedValues]
