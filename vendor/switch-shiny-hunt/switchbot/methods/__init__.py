"""Hunt methods, one module each (base.Method). Adding one is a module plus a line in METHODS."""

from switchbot.methods import soft_reset, walk
from switchbot.methods.base import Method

METHODS: dict[str, Method] = {m.METHOD.name: m.METHOD for m in (soft_reset, walk)}


def get(name: str) -> Method:
    """The registered method; ValueError for an unknown name."""
    try:
        return METHODS[name]
    except KeyError:
        raise ValueError(f"method {name!r} is not one of {tuple(METHODS)}") from None
