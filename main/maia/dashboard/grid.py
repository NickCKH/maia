"""AG Grid value formatters and cell styles shared by the screener and analytics tables."""

from maia.dashboard import theme


def fmt(decimals: int, signed: bool = False, suffix: str = "") -> dict:
    """d3 number format, blank for missing values."""
    spec = f"{'+' if signed else ''},.{decimals}f"
    tail = f" + '{suffix}'" if suffix else ""
    return {"function": f"params.value == null ? '' : d3.format('{spec}')(params.value){tail}"}


# A move in the row's own unit: "+0.52%", "+3.25 bp", "-1.10 pts"
MOVE_FMT = {"function": "params.value == null ? '' : d3.format('+,.2f')(params.value) + "
                        "(params.data.unit === '%' ? '%' : ' ' + params.data.unit)"}

SIGNED_COLOURS = {"styleConditions": [
    {"condition": "params.value > 0", "style": {"color": theme.UP}},
    {"condition": "params.value < 0", "style": {"color": theme.DOWN}},
]}

GRADE_STYLE = {"styleConditions": theme.grade_style_conditions()}
