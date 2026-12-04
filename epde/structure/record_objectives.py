"""Numerical layout shared by per-record equation and system comparisons."""


def ordered_record_keys(keys):
    """Trajectory IDs are integers or strings. Order each group naturally."""
    return sorted(keys, key=lambda key: (isinstance(key, str), key))


def record_objectives(equation, count=None):
    """Interleave a fitted equation's discrepancy and instability by recording."""
    errors = equation._record_wape
    instabilities = equation._record_instability
    if (errors is None or instabilities is None or len(errors) != len(instabilities)
            or (count is not None and len(errors) != count)):
        raise ValueError("Fitted equation has incomplete per-record objectives.")
    return tuple(value for pair in zip(errors, instabilities) for value in pair)
