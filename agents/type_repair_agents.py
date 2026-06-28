# agents/type_repair_agents.py
"""
Type error repair agents — fixes non-numeric values in numeric columns.

1. CoerceRepairAgent   — pd.to_numeric with errors='coerce', fills NaN with median
2. ExtractRepairAgent  — extracts first numeric substring from string values
"""
import numpy as np
import pandas as pd
import re


class BaseTypeAgent:
    name: str = "base_type"

    def repair(self, df: pd.DataFrame, column: str) -> pd.DataFrame:
        raise NotImplementedError


class CoerceRepairAgent(BaseTypeAgent):
    """Coerces column to numeric, fills failed conversions with median."""
    name = "coerce"

    def repair(self, df: pd.DataFrame, column: str) -> pd.DataFrame:
        out = df.copy()
        coerced = pd.to_numeric(out[column], errors="coerce")
        median  = coerced.median()
        out[column] = coerced.fillna(median)
        return out


class ExtractRepairAgent(BaseTypeAgent):
    """
    Extracts the first numeric value found in each cell string.
    E.g. '$1,234.56 USD' → 1234.56
    Falls back to median if no number found.
    """
    name = "extract"

    def repair(self, df: pd.DataFrame, column: str) -> pd.DataFrame:
        out = df.copy()

        def extract_number(val):
            if pd.isna(val):
                return np.nan
            if isinstance(val, (int, float)):
                return float(val)
            match = re.search(r"[-+]?\d*\.?\d+", str(val).replace(",", ""))
            return float(match.group()) if match else np.nan

        out[column] = out[column].apply(extract_number)
        median = out[column].median()
        out[column] = out[column].fillna(median)
        return out


def get_type_agents() -> dict:
    return {
        "coerce":  CoerceRepairAgent(),
        "extract": ExtractRepairAgent(),
    }