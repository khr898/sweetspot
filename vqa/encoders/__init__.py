"""Registry of every supported encoder."""
from . import amd, apple, intel, nvidia, software
from .base import EncoderSpec

REGISTRY: dict[str, EncoderSpec] = {
    spec.key: spec
    for family in (software, apple, nvidia, amd, intel)
    for spec in family.SPECS
}


def get(key: str) -> EncoderSpec:
    return REGISTRY[key]


def all_specs() -> list[EncoderSpec]:
    return list(REGISTRY.values())
