"""Registry of every supported encoder."""
from . import apple, software
from .base import EncoderSpec

REGISTRY: dict[str, EncoderSpec] = {spec.key: spec for spec in software.SPECS + apple.SPECS}


def get(key: str) -> EncoderSpec:
    return REGISTRY[key]


def all_specs() -> list[EncoderSpec]:
    return list(REGISTRY.values())
