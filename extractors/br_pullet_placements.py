"""
Brazil Table Egg Pullet Placements Extractor

Scrapes monthly placements of pullets (pintainhas) for the Brazilian table eggs industry
from OvosOnline, split between white and red.

Source: https://www.ovoonline.com.br/?:=alojamento&tt=atd

Output file: BR_EGGS_PULLET_PLACEMENTS.csv
Columns:
- Year (int)
- Month (int 1-12)
- Date (first day of month)
- PulletsWhite (int, number of white pullets placed)
- PulletsRed (int, number of red pullets placed)

Notes:
- Totals columns on the website are ignored
- Robust to encoding irregularities and minor HTML layout changes
"""

from __future__ import annotations

import logging
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
import requests
from bs4 import BeautifulSoup
from requests.adapters import HTTPAdapter
from requests.packages.urllib3.util.retry import Retry

from import_utils import ensure_datasets_dir, save_dataset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from offline_io import track_run, record_series  # noqa: E402


logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


MONTHS_PT = [
    'Jan', 'Fev', 'Mar', 'Abr', 'Mai', 'Jun',
    'Jul', 'Ago', 'Set', 'Out', 'Nov', 'Dez'
]
MONTH_TO_NUMBER = {name: i + 1 for i, name in enumerate(MONTHS_PT)}


@dataclass
class ParsedTable:
    kind: str  # 'white' or 'red' or 'sum'
    df: pd.DataFrame


class BrPulletPlacementsExtractor:
    def __init__(self):
        self.url = 'https://www.ovoonline.com.br/?:=alojamento&tt=atd'
        self.output_file = 'BR_EGGS_PULLET_PLACEMENTS.csv'
        self.session = self._create_session()

    def _create_session(self) -> requests.Session:
        session = requests.Session()
        retry_strategy = Retry(
            total=5,
            backoff_factor=1.5,
            status_forcelist=[429, 500, 502, 503, 504],
            allowed_methods=["HEAD", "GET", "OPTIONS"]
        )
        adapter = HTTPAdapter(max_retries=retry_strategy)
        session.mount('http://', adapter)
        session.mount('https://', adapter)
        session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/119.0.0.0 Safari/537.36',
            'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8',
            'Accept-Language': 'pt-BR,pt;q=0.9,en-US;q=0.8,en;q=0.7',
            'Connection': 'keep-alive'
        })
        return session

    def _fetch_content(self) -> str:
        # Try multiple decodings to be robust to site encoding issues
        encodings = ['latin1', 'cp1252', 'utf-8']
        response = self.session.get(self.url, timeout=(30, 60), verify=True)
        response.raise_for_status()
        for enc in encodings:
            try:
                return response.content.decode(enc)
            except UnicodeDecodeError:
                continue
        # Fallback with replacement
        return response.content.decode('latin1', errors='replace')

    def _is_month_header(self, columns: List[str]) -> bool:
        # Allow small variations like extra spaces, different cases
        cols_norm = [str(c).strip().title() for c in columns]
        return all(m in cols_norm for m in MONTHS_PT) and any('Total' in c for c in cols_norm)

    def _infer_year_column(self, df: pd.DataFrame) -> Optional[str]:
        # Often the first column contains years, sometimes unnamed
        for col in df.columns:
            try:
                vals = pd.to_numeric(df[col], errors='coerce')
                # Heuristic: at least 3 rows look like years 2000..2100
                year_like = vals.between(1990, 2100).sum()
                if year_like >= 2:
                    return col
            except Exception:
                continue
        return None

    def _normalize_month_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        rename_map: Dict[str, str] = {}
        for col in df.columns:
            c = str(col).strip().title()
            if c in MONTH_TO_NUMBER:
                rename_map[col] = c
            elif c.startswith('Total'):
                rename_map[col] = 'Total'
        if rename_map:
            df = df.rename(columns=rename_map)
        # Keep only month columns and year if present
        keep_cols = []
        year_col = self._infer_year_column(df)
        if year_col:
            keep_cols.append(year_col)
        keep_cols.extend([m for m in MONTHS_PT if m in df.columns])
        if 'Total' in df.columns:
            # We'll ignore totals later, but keep temporarily to help identify structure
            keep_cols.append('Total')
        return df.loc[:, [c for c in keep_cols if c in df.columns]].copy()

    def _coerce_numeric(self, s: pd.Series) -> pd.Series:
        # If already numeric, return as-is to avoid re-parsing artifacts like '9782000.0'
        if pd.api.types.is_numeric_dtype(s):
            return s
        # Remove all non-digits and parse as integer; decimals are not needed for this dataset
        def only_digits(x: object) -> Optional[float]:
            if x is None:
                return None
            text = str(x)
            if not text or text.lower() == 'nan':
                return None
            digits = re.sub(r'\D', '', text)
            if digits == '':
                return None
            try:
                return float(int(digits))
            except Exception:
                return None
        return s.apply(only_digits)

    def _melt_year_month(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        year_col = self._infer_year_column(df)
        if year_col is None:
            # Create a running year index if not present (rare)
            df.insert(0, 'Year', pd.NA)
            year_col = 'Year'
        # Drop total if present
        if 'Total' in df.columns:
            df = df.drop(columns=['Total'])
        # Keep only month columns
        month_cols = [m for m in MONTHS_PT if m in df.columns]
        # Coerce numerics
        for m in month_cols:
            df[m] = self._coerce_numeric(df[m])
        # Clean year column and downcast to int where possible
        df[year_col] = pd.to_numeric(df[year_col], errors='coerce').astype('Int64')
        out = df.melt(id_vars=[year_col], value_vars=month_cols, var_name='MonthName', value_name='Value')
        out = out.rename(columns={year_col: 'Year'})
        out = out.dropna(subset=['Value'])
        out['Month'] = out['MonthName'].map(MONTH_TO_NUMBER)
        out['Date'] = pd.to_datetime(dict(year=out['Year'].astype('int64'), month=out['Month'].astype('int64'), day=1))
        out = out[['Year', 'Month', 'Date', 'Value']].sort_values(['Year', 'Month']).reset_index(drop=True)
        return out

    def _classify_table_kind(self, anchor_text: str) -> Optional[str]:
        t = anchor_text.lower()
        if 'pintainhas brancas' in t:
            return 'white'
        if 'pintainhas vermelhas' in t:
            return 'red'
        if 'somat' in t:
            return 'sum'
        return None

    def _is_months_df(self, df: pd.DataFrame) -> bool:
        if df.shape[1] < 1 or df.empty:
            return False
        col0 = df.iloc[:, 0].astype(str).str.strip().str.title()
        hits = col0.isin(MONTHS_PT).sum()
        return hits >= 10

    def _is_years_header_matrix(self, df: pd.DataFrame) -> bool:
        if df.shape[1] < 2 or df.shape[0] < 5:
            return False
        # Check first row looks like years
        first_row = pd.to_numeric(df.iloc[0, :], errors='coerce')
        if first_row.isna().any():
            return False
        if not ((first_row >= 1990) & (first_row <= 2100)).all():
            return False
        # Below rows should be mostly numeric
        below = df.iloc[1:, :].apply(pd.to_numeric, errors='coerce')
        frac_numeric = below.notna().mean().mean()
        return frac_numeric > 0.6

    def _extract_months_from_table(self, table_html: str) -> Optional[List[str]]:
        try:
            dfs = pd.read_html(table_html, thousands='.', decimal=',')
        except Exception:
            return None
        for df in dfs:
            if self._is_months_df(df):
                months = df.iloc[:, 0].astype(str).str.strip().str.title().tolist()
                # Filter and keep order
                months = [m for m in months if m in MONTHS_PT]
                if len(months) >= 12:
                    return months[:12]
        return None

    def _extract_matrix_from_table(self, table_html: str) -> Optional[pd.DataFrame]:
        try:
            dfs = pd.read_html(table_html, thousands='.', decimal=',')
        except Exception:
            return None
        for df in dfs:
            if self._is_years_header_matrix(df):
                return df
        return None

    def _tidy_from_months_and_matrix(self, months: List[str], matrix: pd.DataFrame) -> pd.DataFrame:
        # Set header to first row (years), keep next rows as monthly values
        header = matrix.iloc[0, :].tolist()
        years = [int(float(y)) for y in header]
        values = matrix.iloc[1:1+len(months), :].apply(pd.to_numeric, errors='coerce')
        values = values.reset_index(drop=True)
        # Build long records
        records: List[Tuple[int, int, float]] = []
        for col_idx, year in enumerate(years):
            col_series = values.iloc[:, col_idx]
            for month_idx, mname in enumerate(months, start=1):
                val = col_series.iloc[month_idx-1] if month_idx-1 < len(col_series) else None
                if pd.isna(val):
                    continue
                records.append((year, month_idx, float(val)))
        tidy = pd.DataFrame(records, columns=['Year', 'Month', 'Value'])
        tidy['Date'] = pd.to_datetime(dict(year=tidy['Year'], month=tidy['Month'], day=1))
        tidy = tidy[['Year', 'Month', 'Date', 'Value']].sort_values(['Year', 'Month']).reset_index(drop=True)
        return tidy

    def _find_series_by_kind(self, soup: BeautifulSoup, kind: str) -> Optional[pd.DataFrame]:
        # Find anchor text first
        pattern = r"Alojamento\s+de\s+Pintainhas\s+Brancas" if kind == 'white' else r"Alojamento\s+de\s+Pintainhas\s+Vermelhas"
        anchors = soup.find_all(string=re.compile(pattern, re.IGNORECASE))
        if not anchors:
            return None
        for s in anchors:
            # Scan forward tables after this text node
            months_list: Optional[List[str]] = None
            matrix_df: Optional[pd.DataFrame] = None
            for tbl in s.find_all_next('table'):
                html = str(tbl)
                if months_list is None:
                    months_list = self._extract_months_from_table(html)
                    if months_list is not None:
                        continue
                if matrix_df is None:
                    matrix_df = self._extract_matrix_from_table(html)
                    if matrix_df is not None:
                        # If we already have months, we can break once both found
                        if months_list is not None:
                            break
                        else:
                            continue
            if months_list is not None and matrix_df is not None:
                return self._tidy_from_months_and_matrix(months_list, matrix_df)
        return None

    def _fallback_all_tables(self, soup: BeautifulSoup) -> List[ParsedTable]:
        # As a fallback, scan all tables and try to detect month headers
        out: List[ParsedTable] = []
        tables = soup.find_all('table')
        for t in tables:
            try:
                dfs = pd.read_html(str(t), thousands='.', decimal=',')
            except Exception:
                continue
            for df in dfs:
                df_norm = self._normalize_month_columns(df)
                if self._is_month_header(df_norm.columns):
                    # Try to guess kind by looking for preceding text
                    text_block = t.get_text(" ", strip=True).lower()
                    kind = None
                    if 'pintainhas brancas' in text_block:
                        kind = 'white'
                    elif 'pintainhas vermelhas' in text_block:
                        kind = 'red'
                    elif 'somat' in text_block:
                        kind = 'sum'
                    else:
                        # If cannot infer, skip to avoid mixing with unrelated tables
                        continue
                    out.append(ParsedTable(kind=kind, df=df_norm))
        return out

    def _process(self, content: str) -> pd.DataFrame:
        soup = BeautifulSoup(content, 'html.parser')
        # New robust approach: stitch series from month list + year matrix near anchors
        white_all = self._find_series_by_kind(soup, 'white')
        red_all = self._find_series_by_kind(soup, 'red')

        if white_all is None and red_all is None:
            # Fallback to old generic scans if needed
            parsed = self._fallback_all_tables(soup)
            if not parsed:
                raise RuntimeError('Could not locate pullet placement tables on source page')
            white_df_list: List[pd.DataFrame] = []
            red_df_list: List[pd.DataFrame] = []
            for item in parsed:
                try:
                    melted = self._melt_year_month(item.df)
                except Exception as e:
                    logger.warning(f"Skipping a table due to parse error: {e}")
                    continue
                if item.kind == 'white':
                    white_df_list.append(melted)
                elif item.kind == 'red':
                    red_df_list.append(melted)
            white_all = pd.concat(white_df_list, ignore_index=True) if white_df_list else None
            red_all = pd.concat(red_df_list, ignore_index=True) if red_df_list else None

        if white_all is None and red_all is None:
            raise RuntimeError('Found tables but could not parse white or red series')

        # Combine into single frame
        # Use outer merge to keep months that appear in one series only
        left_df = white_all.rename(columns={'Value': 'PulletsWhite'}) if white_all is not None else pd.DataFrame(columns=['Year','Month','Date','PulletsWhite'])
        right_df = red_all.rename(columns={'Value': 'PulletsRed'}) if red_all is not None else pd.DataFrame(columns=['Year','Month','Date','PulletsRed'])
        combined = pd.merge(left_df, right_df, on=['Year', 'Month', 'Date'], how='outer')

        # Sort and enforce dtypes
        for col in ['PulletsWhite', 'PulletsRed']:
            if col in combined.columns:
                combined[col] = pd.to_numeric(combined[col], errors='coerce').round(0)
        combined['Year'] = combined['Year'].astype('Int64')
        combined['Month'] = combined['Month'].astype('Int64')
        combined = combined.sort_values(['Year', 'Month']).reset_index(drop=True)

        return combined

    def _validate_monthly_rows(self, df: pd.DataFrame, source: str) -> pd.DataFrame:
        """Validate monthly identities before retaining or replacing published rows."""
        required = {'Year', 'Month', 'Date'}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"{source} pullet data is missing columns: {', '.join(sorted(missing))}")

        clean = df.copy()
        for color in ['PulletsWhite', 'PulletsRed']:
            if color not in clean.columns:
                clean[color] = pd.NA

        years = pd.to_numeric(clean['Year'], errors='coerce')
        months = pd.to_numeric(clean['Month'], errors='coerce')
        dates = pd.to_datetime(clean['Date'], errors='coerce')
        if (
            years.isna().any()
            or months.isna().any()
            or dates.isna().any()
            or (years % 1 != 0).any()
            or (months % 1 != 0).any()
            or not months.between(1, 12).all()
        ):
            raise ValueError(f"{source} pullet data contains invalid monthly identities")

        clean['Year'] = years.astype('Int64')
        clean['Month'] = months.astype('Int64')
        clean['Date'] = dates.dt.normalize()
        expected_dates = pd.to_datetime(
            dict(year=clean['Year'].astype(int), month=clean['Month'].astype(int), day=1)
        )
        if not clean['Date'].eq(expected_dates).all():
            raise ValueError(f"{source} pullet dates do not match their Year and Month")
        if clean.duplicated(['Date']).any() or clean.duplicated(['Year', 'Month']).any():
            raise ValueError(f"{source} pullet data contains duplicate monthly identities")

        for color in ['PulletsWhite', 'PulletsRed']:
            clean[color] = pd.to_numeric(clean[color], errors='coerce').round(0)
        return clean[['Year', 'Month', 'Date', 'PulletsWhite', 'PulletsRed']]

    def _merge_with_existing(self, incoming: pd.DataFrame) -> pd.DataFrame:
        """Keep accepted months that a rolling source table no longer provides."""
        incoming = self._validate_monthly_rows(incoming, 'Incoming')
        existing_file = ensure_datasets_dir() / self.output_file
        if not existing_file.exists():
            return incoming.sort_values('Date').reset_index(drop=True)

        existing = self._validate_monthly_rows(
            pd.read_csv(existing_file, encoding='utf-8-sig'), 'Existing accepted'
        )
        existing_by_date = existing.set_index('Date')
        incoming_by_date = incoming.set_index('Date')
        dates = existing_by_date.index.union(incoming_by_date.index)
        merged = pd.DataFrame(index=dates)
        for column in ['Year', 'Month', 'PulletsWhite', 'PulletsRed']:
            merged[column] = (
                incoming_by_date[column].reindex(dates).combine_first(
                    existing_by_date[column].reindex(dates)
                )
            )

        merged = merged.reset_index().rename(columns={'index': 'Date'})
        return self._validate_monthly_rows(merged, 'Merged').sort_values('Date').reset_index(drop=True)

    def _save(self, df: pd.DataFrame) -> None:
        out_dir = ensure_datasets_dir()
        save_dataset(df, out_dir / self.output_file, index=False)
        logger.info(f"Saved pullet placements to {out_dir}/{self.output_file}")

    def extract(self) -> pd.DataFrame:
        logger.info('Fetching OvosOnline pullet placement page...')
        content = self._fetch_content()
        logger.info('Parsing tables...')
        df = self._merge_with_existing(self._process(content))
        self._save(df)
        # Log last available month if possible
        try:
            latest = df.dropna(subset=['Date']).sort_values('Date').iloc[-1]
            logger.info(
                f"Latest month parsed: {latest['Date'].date()} - White: {latest.get('PulletsWhite', pd.NA)}, Red: {latest.get('PulletsRed', pd.NA)}"
            )
        except Exception:
            pass
        return df


def main():
    with track_run("br_pullet_placements") as stats:
        extractor = BrPulletPlacementsExtractor()
        df = extractor.extract()
        try:
            tail = df.sort_values('Date').tail(6)
            print(tail.to_string(index=False))
        except Exception:
            pass

        value_cols = [c for c in ['PulletsWhite', 'PulletsRed'] if c in df.columns]
        long = (
            df.melt(id_vars=['Date'], value_vars=value_cols, var_name='color', value_name='value')
            .assign(value=lambda d: pd.to_numeric(d['value'], errors='coerce'))
            .dropna(subset=['value'])
        )
        long['color'] = long['color'].map({'PulletsWhite': 'white', 'PulletsRed': 'red'})
        long['dims'] = long['color'].map(lambda c: {'color': c})
        long = long.rename(columns={'Date': 'date'})
        long['date'] = pd.to_datetime(long['date']).dt.date
        long = long[['date', 'value', 'dims']]

        result = record_series(long, series_id="BR_EGGS_PULLET_PLACEMENTS", run_id=stats["run_id"])
        stats["rows_written"] += result.rows_written
        stats["rows_added"] += result.rows_added
        stats["rows_revised"] += result.rows_revised
        logger.info(f"Compatibility hook: processed {result.rows_written}, added {result.rows_added}, revised {result.rows_revised}")


if __name__ == '__main__':
    main()


