"""Shared exceptions for invalid table specifications."""

from collections.abc import Collection, Sequence


class SpecError(ValueError):
    """Raised when a table specification is internally inconsistent."""


class ColumnNotFoundError(KeyError):
    """Raised when a specification names a column absent from the frame."""


def missing_columns(
    names: Sequence[str], available: Sequence[str], *, index_names: Collection[object] = ()
) -> ColumnNotFoundError:
    """Describe the absent columns `names`, saying so when one is a pandas index level."""
    message = f"Columns {list(names)} are not in the frame. Available columns: {list(available)}."
    levels = [name for name in names if name in index_names]
    if levels:
        message += f" {levels} are in the index: call `.reset_index()` first."
    return ColumnNotFoundError(message)
