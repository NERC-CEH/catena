"""A unit-safe, scalable foundation for building configurable xarray data pipelines and forward models.

This module is a placeholder. Replace it with your own — the point of the
placeholder is to give the project a real public API, so that the linter, the
type checker, the test suite and the API reference all have something to act on
from the first commit.
"""

__all__ = ["greet"]


def greet(name: str = "world") -> str:
    """Build a friendly greeting.

    Parameters
    ----------
    name
        Who to greet.

    Returns
    -------
    str
        The greeting.

    Examples
    --------
    >>> greet()
    'Hello, world!'
    >>> greet("catena")
    'Hello, catena!'
    """
    return f"Hello, {name}!"
