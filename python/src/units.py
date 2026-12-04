import pint

ureg = pint.UnitRegistry()
ureg.Quantity


def conversion_factor(from_unit, to_unit):
    return (1 * ureg(from_unit)).to(to_unit).magnitude
