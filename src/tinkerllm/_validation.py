def is_integer(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)
