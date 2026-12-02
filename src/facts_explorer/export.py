"""Exports built in memory: a chart as PDF or PNG, a table as Excel, and the file names they get."""
import re
from io import BytesIO

import altair as alt
import pandas as pd
import vl_convert


def pdf_bytes(chart: alt.TopLevelMixin) -> bytes:
    return vl_convert.vegalite_to_pdf(chart.to_json())


def png_bytes(chart: alt.TopLevelMixin) -> bytes:
    return vl_convert.vegalite_to_png(chart.to_json(), scale=2)


def excel_bytes(df: pd.DataFrame, sheet: str) -> bytes:
    out = BytesIO()
    df.to_excel(out, sheet_name=sheet, index=False, engine="openpyxl")
    return out.getvalue()


def export_filename(page: str, parts: list[str], ext: str) -> str:
    """facts_<page>_<parts joined by _>.<ext>, with every character outside [A-Za-z0-9._-] replaced by -."""
    return re.sub(r"[^A-Za-z0-9._-]", "-", f"{'_'.join(['facts', page, *parts])}.{ext}")
