"""Colours, fonts and the grade heat scale, shared by the table, card and charts."""

FONT_FAMILY = "Poppins, 'Segoe UI', sans-serif"
FONT_URL = "https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600&display=swap"

ACCENT = "#37474F"
PAGE_BG = "#F2F3F5"
PAPER_BG = "#FFFFFF"
FONT_COLOR = "#263238"
MUTED = "#90A4AE"
GRID = "#E6E9EC"

UP = "#2E7D32"
DOWN = "#C62828"
SIGNAL_LINE = "#FB8C00"

# Grade heat scale: (lower bound, colour, bold). Bold red -> red -> orange -> green -> bold green.
GRADE_BANDS = [
    (80, "#1B5E20", True),
    (60, "#43A047", False),
    (40, "#FB8C00", False),
    (20, "#E53935", False),
    (0, "#B71C1C", True),
]


def grade_style(value) -> dict:
    """Text style for a 0-100 grade (empty for missing)."""
    if value is None or value != value:  # None or NaN
        return {"color": MUTED}
    for lower, colour, bold in GRADE_BANDS:
        if value >= lower:
            return {"color": colour, "fontWeight": 700 if bold else 500}
    return {"color": GRADE_BANDS[-1][1], "fontWeight": 700}


def grade_style_conditions(field: str = "params.value") -> list[dict]:
    """The same heat scale as dash-ag-grid cellStyle conditions (mutually exclusive bands)."""
    conds, upper = [], None
    for lower, colour, bold in GRADE_BANDS:
        cond = f"{field} != null && {field} >= {lower}" + (f" && {field} < {upper}" if upper else "")
        conds.append({"condition": cond, "style": {"color": colour, "fontWeight": 700 if bold else 500}})
        upper = lower
    return conds


# Signed seasonality grade (-100..+100): (lower bound, colour, bold). Near zero is muted grey,
# so only real patterns catch the eye.
def signed_grade_style(value) -> dict:
    """Text style for a signed grade, same bands as signed_grade_conditions."""
    if value is None or value != value:
        return {"color": MUTED}
    if value >= 60:
        return {"color": "#1B5E20", "fontWeight": 700}
    if value >= 20:
        return {"color": "#43A047", "fontWeight": 500}
    if value > -20:
        return {"color": MUTED, "fontWeight": 400}
    if value > -60:
        return {"color": "#E53935", "fontWeight": 500}
    return {"color": "#B71C1C", "fontWeight": 700}


def signed_grade_conditions(field: str = "params.value") -> list[dict]:
    """AG Grid cellStyle conditions for the signed grade: >=60 bold green, 20..60 green,
    -20..20 grey, -60..-20 red, <=-60 bold red."""
    bands = [(f"{field} >= 60", "#1B5E20", 700), (f"{field} >= 20 && {field} < 60", "#43A047", 500),
             (f"{field} > -20 && {field} < 20", MUTED, 400), (f"{field} > -60 && {field} <= -20", "#E53935", 500),
             (f"{field} <= -60", "#B71C1C", 700)]
    return [{"condition": f"{field} != null && {c}", "style": {"color": col, "fontWeight": w}} for c, col, w in bands]


# 4-band diverging text scale (no orange midtone): bold red, red | green, bold green
DIVERGING_BANDS = [("#B71C1C", 700), ("#E53935", 500), ("#43A047", 500), ("#1B5E20", 700)]


def diverging_conditions(red_end: float, green_end: float) -> list[dict]:
    """AG Grid cellStyle conditions mapping values from `red_end` (bold red) to `green_end` (bold
    green) in four equal bands; values beyond either end saturate. Pass red_end > green_end to
    reverse the scale (e.g. DTW: 1 = red, 0 = green)."""
    t = f"((params.value - ({red_end})) / ({green_end - red_end}))"
    bounds = [None, 0.25, 0.5, 0.75, None]
    conds = []
    for k, (colour, weight) in enumerate(DIVERGING_BANDS):
        lo, hi = bounds[k], bounds[k + 1]
        cond = "params.value != null" + (f" && {t} >= {lo}" if lo is not None else "") + \
               (f" && {t} < {hi}" if hi is not None else "")
        conds.append({"condition": cond, "style": {"color": colour, "fontWeight": weight}})
    return conds
