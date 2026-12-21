from decimal import Decimal


def floor_step(value, step):
    if step <= 0:
        raise ValueError("Exchange step must be positive")
    unit = Decimal(str(step))
    return float((Decimal(str(value)) // unit) * unit)
