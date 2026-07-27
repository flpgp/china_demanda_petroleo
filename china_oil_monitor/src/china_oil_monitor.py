from __future__ import annotations

import argparse
import calendar
import hashlib
import json
import logging
import math
import re
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from io import StringIO
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import urljoin

import matplotlib.pyplot as plt

# Tema visual padrão para todos os gráficos do projeto
CHART_BG = "#163658"
CHART_TEXT = "#F3F6FA"
CHART_GRID = "#89A6C6"
CHART_HIST = "#D7D2CD"
CHART_MEDIAN = "#FCFC30"
CHART_BAND_50 = "#467DC3"
CHART_BAND_90 = "#A7C7E7"
CHART_ACCENT = "#FFB86B"
CHART_ALT = "#7FDBFF"

def _apply_chart_theme(ax):
    ax.set_facecolor(CHART_BG)
    ax.grid(True, color=CHART_GRID, alpha=0.25, linewidth=0.8)
    for spine in ax.spines.values():
        spine.set_color(CHART_TEXT)
    ax.tick_params(colors=CHART_TEXT)
    ax.xaxis.label.set_color(CHART_TEXT)
    ax.yaxis.label.set_color(CHART_TEXT)
    ax.title.set_color(CHART_TEXT)
    leg = ax.get_legend()
    if leg is not None:
        frame = leg.get_frame()
        frame.set_facecolor(CHART_BG)
        frame.set_edgecolor(CHART_TEXT)
        for text in leg.get_texts():
            text.set_color(CHART_TEXT)

def _new_themed_figure(figsize=(11, 6)):
    fig, ax = plt.subplots(figsize=figsize)
    fig.patch.set_facecolor(CHART_BG)
    return fig, ax

import numpy as np
import pandas as pd
import requests
import yaml
from bs4 import BeautifulSoup
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

LOGGER = logging.getLogger("china_oil_monitor")
FLOW_MAP = {
    "TOTIMPSB": "imports_kbd",
    "INDPROD": "production_kbd",
    "REFINOBS": "refinery_intake_kbd",
    "TOTEXPSB": "exports_kbd",
    "STOCKCH": "reported_stock_change_kbd",
    "CLOSTLV": "reported_closing_stock_kbbl",
}
MONTHS = {
    month.lower(): idx
    for idx, month in enumerate(calendar.month_name)
    if month
}


class MonitorError(RuntimeError):
    pass


@dataclass
class SourceFrame:
    name: str
    data: pd.DataFrame
    notes: list[str]


class HttpClient:
    def __init__(self, cfg: dict[str, Any], cache_dir: Path, offline: bool = False):
        self.timeout = int(cfg.get("timeout_seconds", 40))
        self.cache_days = int(cfg.get("cache_days", 7))
        self.offline = offline
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.session = requests.Session()
        retries = Retry(
            total=int(cfg.get("retries", 3)),
            backoff_factor=1.0,
            status_forcelist=[429, 500, 502, 503, 504],
            allowed_methods=["GET"],
        )
        self.session.mount("https://", HTTPAdapter(max_retries=retries))
        self.session.mount("http://", HTTPAdapter(max_retries=retries))
        self.session.headers.update({"User-Agent": cfg.get("user_agent", "ChinaOilMonitor/1.0")})

    def _cache_path(self, url: str, suffix: str = ".bin") -> Path:
        digest = hashlib.sha256(url.encode("utf-8")).hexdigest()[:20]
        return self.cache_dir / f"{digest}{suffix}"

    def get_bytes(self, url: str, cache_path: Path | None = None, force: bool = False) -> bytes:
        path = cache_path or self._cache_path(url)
        fresh = path.exists() and datetime.now() - datetime.fromtimestamp(path.stat().st_mtime) < timedelta(days=self.cache_days)
        if path.exists() and (fresh or self.offline) and not force:
            return path.read_bytes()
        if self.offline:
            raise MonitorError(f"Arquivo não encontrado no cache em modo offline: {path}")
        response = self.session.get(url, timeout=self.timeout)
        response.raise_for_status()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(response.content)
        return response.content

    def get_text(self, url: str, force: bool = False) -> str:
        path = self._cache_path(url, ".html")
        raw = self.get_bytes(url, path, force=force)
        return raw.decode("utf-8", errors="replace")


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def project_root_from_config(config_path: Path) -> Path:
    return config_path.resolve().parent


def numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series.replace({"-": np.nan, "x": np.nan, "X": np.nan, "": np.nan}), errors="coerce")


def days_in_period(period: str) -> int:
    year, month = map(int, period.split("-"))
    return calendar.monthrange(year, month)[1]


def tons_to_kbd(million_tons: float, period: str, barrel_per_ton: float, period_days: int | None = None) -> float:
    days = period_days or days_in_period(period)
    return million_tons * 1_000_000 * barrel_per_ton / days / 1_000


def jodi_candidate_urls(cfg: dict[str, Any], year: int, current_year: int) -> list[str]:
    """Return JODI annual-file URLs in the order most likely to exist.

    JODI currently uses a special filename for the year-to-date/current-year
    file (for example, ``primaryyear2026.csv``), while completed historical
    years use the shorter filename (for example, ``2025.csv``).  The fallback
    keeps the routine compatible if JODI changes which variant is published.
    """
    current_template = cfg.get("annual_primary_url")
    archive_template = cfg.get("annual_archive_url")

    if not archive_template and current_template:
        archive_template = current_template.replace("primaryyear{year}", "{year}")

    candidates: list[str] = []
    preferred_templates = (
        [current_template, archive_template]
        if year == current_year
        else [archive_template, current_template]
    )
    for template in preferred_templates:
        if not template:
            continue
        url = template.format(year=year)
        if url not in candidates:
            candidates.append(url)
    return candidates


def download_jodi(cfg: dict[str, Any], client: HttpClient, raw_dir: Path) -> SourceFrame:
    if not cfg.get("enabled", True):
        return SourceFrame("jodi", pd.DataFrame(), ["JODI desabilitado no config.yaml."])
    current_year = datetime.now().year
    years_back = int(cfg.get("years_back", 2))
    frames: list[pd.DataFrame] = []
    notes: list[str] = []
    for year in range(current_year - years_back + 1, current_year + 1):
        local = raw_dir / f"jodi_primary_{year}.csv"
        candidate_urls = jodi_candidate_urls(cfg, year, current_year)
        errors: list[str] = []
        loaded = False

        for url in candidate_urls:
            try:
                content = client.get_bytes(url, cache_path=local)
                frame = pd.read_csv(StringIO(content.decode("utf-8", errors="replace")), low_memory=False)
                frames.append(frame)
                notes.append(f"JODI {year}: {len(frame):,} linhas carregadas de {url}")
                loaded = True
                break
            except Exception as exc:
                errors.append(f"{url} -> {exc}")

        if not loaded:
            detail = " | ".join(errors) if errors else "nenhuma URL candidata configurada"
            LOGGER.warning("Falha no JODI %s após testar os endereços disponíveis: %s", year, detail)
            notes.append(f"JODI {year}: falha após testar {len(candidate_urls)} endereço(s) ({detail}).")

    if not frames:
        return SourceFrame("jodi", pd.DataFrame(), notes)
    raw = pd.concat(frames, ignore_index=True)
    mask = (
        raw["REF_AREA"].astype(str).eq(cfg.get("country_code", "CN"))
        & raw["ENERGY_PRODUCT"].astype(str).eq(cfg.get("energy_product", "CRUDEOIL"))
        & raw["UNIT_MEASURE"].astype(str).eq(cfg.get("unit", "KBD"))
        & raw["FLOW_BREAKDOWN"].isin(FLOW_MAP)
    )
    selected = raw.loc[mask, ["TIME_PERIOD", "FLOW_BREAKDOWN", "OBS_VALUE", "ASSESSMENT_CODE"]].copy()
    selected["value"] = numeric(selected["OBS_VALUE"])
    pivot = selected.pivot_table(index="TIME_PERIOD", columns="FLOW_BREAKDOWN", values="value", aggfunc="last")
    pivot = pivot.rename(columns=FLOW_MAP).reset_index().rename(columns={"TIME_PERIOD": "period"})
    pivot["period"] = pivot["period"].astype(str).str[:7]
    pivot["source_core"] = "JODI-Oil"
    pivot["source_url"] = "https://www.jodidata.org/oil/database/data-downloads.aspx"
    return SourceFrame("jodi", pivot.sort_values("period"), notes)


def parse_release_period(title: str) -> tuple[str | None, int | None]:
    lower = title.lower()
    year_match = re.search(r"(20\d{2})", title)
    if not year_match:
        return None, None
    year = int(year_match.group(1))
    if "january to february" in lower or "from january to february" in lower:
        days = 29 + 31 if calendar.isleap(year) else 28 + 31
        return f"{year}-02", days
    for name, month in MONTHS.items():
        if name in lower:
            return f"{year}-{month:02d}", calendar.monthrange(year, month)[1]
    return None, None


def extract_first_float(patterns: Iterable[str], text: str) -> float | None:
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE | re.DOTALL)
        if match:
            return float(match.group(1).replace(",", ""))
    return None


def fetch_nbs_latest(cfg: dict[str, Any], client: HttpClient) -> SourceFrame:
    if not cfg.get("enabled", True):
        return SourceFrame("nbs", pd.DataFrame(), ["NBS desabilitado no config.yaml."])
    notes: list[str] = []
    try:
        html = client.get_text(cfg["index_url"], force=True)
        soup = BeautifulSoup(html, "lxml")
        candidates: list[tuple[str, str]] = []
        for anchor in soup.find_all("a", href=True):
            text = " ".join(anchor.get_text(" ", strip=True).split())
            if "Energy Production" in text:
                candidates.append((text, urljoin(cfg["index_url"], anchor["href"])))
        candidates = sorted(set(candidates), reverse=True)
        if not candidates:
            raise MonitorError("Nenhum link 'Energy Production' encontrado no índice NBS.")
        barrel_per_ton = float(cfg.get("barrel_per_metric_ton", 7.33))
        records: list[dict[str, Any]] = []
        for title, url in candidates[:18]:
            period, period_days = parse_release_period(title)
            if not period or not period_days:
                continue
            page = client.get_text(url, force=True)
            text = " ".join(BeautifulSoup(page, "lxml").get_text(" ", strip=True).split())
            production_mt = extract_first_float([
                r"crude oil production.*?was\s+([\d.,]+)\s+million tons",
                r"production of crude oil.*?was\s+([\d.,]+)\s+million tons",
            ], text)
            refinery_mt = extract_first_float([
                r"processing volume of crude oil.*?was\s+([\d.,]+)\s+million tons",
                r"crude oil processing volume.*?was\s+([\d.,]+)\s+million tons",
                r"processing volume.*?crude oil.*?was\s+([\d.,]+)\s+million tons",
            ], text)
            if production_mt is None and refinery_mt is None:
                continue
            # Jan-fev é um período agregado. O valor em kbd representa a média diária do bimestre.
            records.append({
                "period": period,
                "production_kbd": tons_to_kbd(production_mt, period, barrel_per_ton, period_days) if production_mt is not None else np.nan,
                "refinery_intake_kbd": tons_to_kbd(refinery_mt, period, barrel_per_ton, period_days) if refinery_mt is not None else np.nan,
                "nbs_production_million_tons": production_mt,
                "nbs_refinery_million_tons": refinery_mt,
                "source_production": url if production_mt is not None else "",
                "source_refinery": url if refinery_mt is not None else "",
                "source_core": "NBS",
            })
        if not records:
            raise MonitorError("O NBS foi acessado, mas os valores não foram extraídos.")
        frame = pd.DataFrame(records).drop_duplicates("period", keep="first").sort_values("period")
        notes.append(f"NBS: {len(frame)} observações extraídas do índice oficial.")
        return SourceFrame("nbs", frame, notes)
    except Exception as exc:
        notes.append(f"NBS: falha de coleta automática ({exc}). Use manual_overrides.csv se necessário.")
        LOGGER.warning(notes[-1])
        return SourceFrame("nbs", pd.DataFrame(), notes)


def flatten_columns(columns: pd.Index) -> list[str]:
    output: list[str] = []
    for col in columns:
        if isinstance(col, tuple):
            output.append(" ".join(str(part) for part in col if str(part) != "nan").strip())
        else:
            output.append(str(col).strip())
    return output


def parse_gacc_crude_table(page_html: str, title: str, url: str, barrel_per_ton: float) -> dict[str, Any] | None:
    period, period_days = parse_release_period(title)
    if not period or not period_days:
        return None
    try:
        tables = pd.read_html(StringIO(page_html))
    except ValueError:
        return None
    for table in tables:
        table.columns = flatten_columns(table.columns)
        as_text = table.astype(str)
        row_mask = as_text.apply(lambda row: row.str.contains("Crude Petroleum Oil", case=False, na=False).any(), axis=1)
        if not row_mask.any():
            continue
        row = table.loc[row_mask].iloc[0]
        unit = ""
        for col in table.columns:
            if "unit" in col.lower() or "qty" in col.lower():
                candidate = str(row[col])
                if "ton" in candidate.lower():
                    unit = candidate
                    break
        candidates: list[tuple[str, float]] = []
        for col in table.columns:
            label = col.lower()
            if "value" in label or "total" in label or "year-on-year" in label:
                continue
            value = pd.to_numeric(str(row[col]).replace(",", ""), errors="coerce")
            if pd.notna(value):
                candidates.append((col, float(value)))
        if not candidates:
            continue
        qty = candidates[0][1]
        if "10,000" in unit or "10000" in unit:
            million_tons = qty / 100.0
        elif "million" in unit.lower():
            million_tons = qty
        elif "ton" in unit.lower():
            million_tons = qty / 1_000_000.0
        else:
            # As tabelas GACC de major imports normalmente usam 10.000 toneladas.
            million_tons = qty / 100.0
        return {
            "period": period,
            "imports_kbd": tons_to_kbd(million_tons, period, barrel_per_ton, period_days),
            "gacc_imports_million_tons": million_tons,
            "source_imports": url,
            "source_core": "GACC",
        }
    return None


def fetch_gacc_latest(cfg: dict[str, Any], client: HttpClient) -> SourceFrame:
    if not cfg.get("enabled", True):
        return SourceFrame("gacc", pd.DataFrame(), ["GACC desabilitado no config.yaml."])
    notes: list[str] = []
    try:
        html = client.get_text(cfg["index_url"], force=True)
        soup = BeautifulSoup(html, "lxml")
        links: list[tuple[str, str]] = []
        for anchor in soup.find_all("a", href=True):
            title = " ".join(anchor.get_text(" ", strip=True).split())
            if "Major Imports by Quantity and Value" in title:
                links.append((title, urljoin(cfg["index_url"], anchor["href"])))
        records: list[dict[str, Any]] = []
        for title, url in links[:24]:
            page = client.get_text(url, force=True)
            record = parse_gacc_crude_table(page, title, url, float(cfg.get("barrel_per_metric_ton", 7.33)))
            if record:
                records.append(record)
        if not records:
            raise MonitorError("Nenhuma tabela mensal de crude foi extraída.")
        frame = pd.DataFrame(records).drop_duplicates("period", keep="first").sort_values("period")
        notes.append(f"GACC: {len(frame)} observações de importação extraídas.")
        return SourceFrame("gacc", frame, notes)
    except Exception as exc:
        notes.append(f"GACC: falha de coleta automática ({exc}). Use JODI ou manual_overrides.csv.")
        LOGGER.warning(notes[-1])
        return SourceFrame("gacc", pd.DataFrame(), notes)


def fetch_fred_brent(cfg: dict[str, Any], client: HttpClient, raw_dir: Path) -> SourceFrame:
    if not cfg.get("enabled", True):
        return SourceFrame("fred", pd.DataFrame(), ["FRED desabilitado no config.yaml."])
    notes: list[str] = []
    try:
        content = client.get_bytes(cfg["csv_url"], cache_path=raw_dir / "fred_DCOILBRENTEU.csv")
        frame = pd.read_csv(StringIO(content.decode("utf-8", errors="replace")))
        date_col = frame.columns[0]
        value_col = frame.columns[1]
        frame[date_col] = pd.to_datetime(frame[date_col], errors="coerce")
        frame[value_col] = pd.to_numeric(frame[value_col], errors="coerce")
        frame = frame.dropna().set_index(date_col)[value_col].resample("ME").mean().rename("brent_usd_bbl").reset_index()
        frame["period"] = frame[date_col].dt.strftime("%Y-%m")
        frame = frame[["period", "brent_usd_bbl"]]
        notes.append(f"FRED: {len(frame)} médias mensais de Brent carregadas.")
        return SourceFrame("fred", frame, notes)
    except Exception as exc:
        notes.append(f"FRED: falha ({exc}).")
        LOGGER.warning(notes[-1])
        return SourceFrame("fred", pd.DataFrame(), notes)


def load_manual(path: Path) -> SourceFrame:
    if not path.exists():
        return SourceFrame("manual", pd.DataFrame(), [f"Arquivo manual inexistente: {path}"])
    frame = pd.read_csv(path, dtype={"period": str})
    if frame.empty:
        return SourceFrame("manual", frame, ["Manual overrides: nenhuma linha preenchida."])
    for col in ["imports_kbd", "production_kbd", "refinery_intake_kbd", "exports_kbd", "external_stock_change_kbd"]:
        if col in frame:
            frame[col] = pd.to_numeric(frame[col], errors="coerce")
    frame["source_core"] = "Manual"
    return SourceFrame("manual", frame, [f"Manual overrides: {len(frame)} linhas carregadas."])


def merge_sources(jodi: pd.DataFrame, nbs: pd.DataFrame, gacc: pd.DataFrame, manual: pd.DataFrame, fred: pd.DataFrame) -> pd.DataFrame:
    periods: set[str] = set()
    for frame in [jodi, nbs, gacc, manual, fred]:
        if not frame.empty and "period" in frame:
            periods.update(frame["period"].dropna().astype(str))
    result = pd.DataFrame({"period": sorted(periods)})
    if result.empty:
        raise MonitorError("Nenhuma série foi coletada.")

    def indexed(frame: pd.DataFrame) -> pd.DataFrame:
        return frame.drop_duplicates("period", keep="last").set_index("period") if not frame.empty else pd.DataFrame()

    sources = {"jodi": indexed(jodi), "nbs": indexed(nbs), "gacc": indexed(gacc), "manual": indexed(manual), "fred": indexed(fred)}
    result = result.set_index("period")
    value_rules = {
        "imports_kbd": ["manual", "gacc", "jodi"],
        "production_kbd": ["manual", "nbs", "jodi"],
        "refinery_intake_kbd": ["manual", "nbs", "jodi"],
        "exports_kbd": ["manual", "jodi"],
        "external_stock_change_kbd": ["manual", "jodi"],
        "brent_usd_bbl": ["fred"],
    }
    source_columns = {
        "imports_kbd": "source_imports",
        "production_kbd": "source_production",
        "refinery_intake_kbd": "source_refinery",
        "exports_kbd": "source_exports",
    }
    for variable, priority in value_rules.items():
        result[variable] = np.nan
        result[f"provider_{variable}"] = ""
        for name in reversed(priority):
            frame = sources[name]
            if frame.empty or variable not in frame:
                continue
            aligned = frame[variable].reindex(result.index)
            mask = aligned.notna()
            result.loc[mask, variable] = aligned.loc[mask]
            result.loc[mask, f"provider_{variable}"] = name.upper()
        if variable in source_columns:
            result[source_columns[variable]] = ""
            for name in reversed(priority):
                frame = sources[name]
                col = source_columns[variable]
                if frame.empty or col not in frame:
                    continue
                aligned = frame[col].reindex(result.index).fillna("")
                mask = aligned.astype(str).str.len().gt(0)
                result.loc[mask, col] = aligned.loc[mask]
    result = result.reset_index()
    return result.sort_values("period")


def calculate_history(frame: pd.DataFrame, model_cfg: dict[str, Any]) -> pd.DataFrame:
    output = frame.copy()
    for col in ["imports_kbd", "production_kbd", "refinery_intake_kbd", "exports_kbd"]:
        if col not in output:
            output[col] = np.nan
    output["exports_kbd"] = output["exports_kbd"].fillna(0.0)
    other = float(model_cfg.get("other_uses_and_statistical_difference_kbd", 0.0))
    output["other_uses_statdiff_kbd"] = other
    output["implied_stock_change_kbd"] = (
        output["imports_kbd"]
        + output["production_kbd"]
        - output["refinery_intake_kbd"]
        - output["exports_kbd"]
        - other
    )
    prefer_external = bool(model_cfg.get("prefer_external_stock_change", False))
    if prefer_external and "external_stock_change_kbd" in output:
        output["selected_stock_change_kbd"] = output["external_stock_change_kbd"].combine_first(output["implied_stock_change_kbd"])
    else:
        output["selected_stock_change_kbd"] = output["implied_stock_change_kbd"]
    output["days"] = output["period"].map(days_in_period)
    output["monthly_stock_change_mmbbl"] = output["selected_stock_change_kbd"] * output["days"] / 1_000
    output["stock_direction"] = np.select(
        [output["selected_stock_change_kbd"] > 0, output["selected_stock_change_kbd"] < 0],
        ["Acumulação", "Retirada"],
        default="Estável",
    )
    initial_period = str(model_cfg["initial_stock_period"])
    initial_stock = float(model_cfg["initial_stock_mmbbl"])
    output["estimated_stock_mmbbl"] = np.nan
    running = initial_stock
    for idx, row in output.iterrows():
        if row["period"] <= initial_period:
            continue
        change = row["monthly_stock_change_mmbbl"]
        if pd.notna(change):
            running += float(change)
        output.at[idx, "estimated_stock_mmbbl"] = running
    output["imports_vs_baseline_pct"] = output["imports_kbd"] / float(model_cfg["baseline_imports_kbd"]) * 100
    return output


def months_to_floor(current_stock: float, floor: float, drawdown_kbd: float, days_per_month: float) -> float:
    if current_stock <= floor:
        return 0.0
    if drawdown_kbd <= 0:
        return math.inf
    return (current_stock - floor) * 1_000 / (drawdown_kbd * days_per_month)


def calculate_scenarios(history: pd.DataFrame, model_cfg: dict[str, Any]) -> pd.DataFrame:
    valid = history.dropna(subset=["imports_kbd", "production_kbd", "refinery_intake_kbd"])
    if valid.empty:
        raise MonitorError("Não há observação completa para calcular os cenários.")
    latest = valid.iloc[-1]
    current_stock = latest.get("estimated_stock_mmbbl")
    if pd.isna(current_stock):
        current_stock = float(model_cfg["initial_stock_mmbbl"])
    production = float(latest["production_kbd"])
    exports = float(latest.get("exports_kbd", 0.0) or 0.0)
    other = float(model_cfg.get("other_uses_and_statistical_difference_kbd", 0.0))
    import_levels = sorted(set([float(latest["imports_kbd"]), *map(float, model_cfg.get("scenario_imports_kbd", []))]))
    refinery_levels = sorted(set([float(latest["refinery_intake_kbd"]), *map(float, model_cfg.get("scenario_refinery_intake_kbd", []))]))
    floors = list(map(float, model_cfg.get("strategic_floors_mmbbl", [model_cfg["central_floor_mmbbl"]])))
    baseline_imports = float(model_cfg["baseline_imports_kbd"])
    days_per_month = float(model_cfg.get("days_per_month_scenario", 30.4375))
    rows: list[dict[str, Any]] = []
    for imports in import_levels:
        for refinery in refinery_levels:
            drawdown = refinery + exports + other - imports - production
            for floor in floors:
                months = months_to_floor(float(current_stock), floor, drawdown, days_per_month)
                rows.append({
                    "latest_period": latest["period"],
                    "current_stock_mmbbl": float(current_stock),
                    "strategic_floor_mmbbl": floor,
                    "target_imports_kbd": imports,
                    "refinery_intake_kbd": refinery,
                    "production_kbd": production,
                    "exports_kbd": exports,
                    "other_uses_statdiff_kbd": other,
                    "daily_drawdown_kbd": drawdown,
                    "monthly_drawdown_mmbbl": max(drawdown, 0) * days_per_month / 1_000,
                    "months_to_floor": months,
                    "market_absence_pct": max(0.0, 1 - imports / baseline_imports) * 100,
                    "still_importing_pct_of_baseline": imports / baseline_imports * 100,
                })
    return pd.DataFrame(rows)



def linear_transition(start: float, end: float, months_to_target: int, horizon: int) -> np.ndarray:
    """Cria uma trajetória linear que converge ao alvo e depois permanece constante."""
    months_to_target = max(int(months_to_target), 1)
    values: list[float] = []
    for month in range(horizon):
        fraction = min((month + 1) / months_to_target, 1.0)
        values.append(start + fraction * (end - start))
    return np.asarray(values, dtype=float)


def calculate_forecast_intervals(history: pd.DataFrame, forecast_cfg: dict[str, Any], model_cfg: dict[str, Any]) -> pd.DataFrame:
    """
    Projeta o estoque por Monte Carlo e devolve percentis condicionais às hipóteses.

    As bandas não são intervalos econométricos estritos: representam a distribuição
    de trajetórias obtida a partir dos cenários, pesos e choques definidos no YAML.
    """
    valid = history.dropna(subset=["imports_kbd", "production_kbd", "refinery_intake_kbd", "estimated_stock_mmbbl"])
    if valid.empty:
        raise MonitorError("Não há observação completa para projetar os estoques.")

    latest = valid.iloc[-1]
    latest_date = pd.to_datetime(str(latest["period"]) + "-01")
    current_stock = float(latest["estimated_stock_mmbbl"])
    current_imports = float(latest["imports_kbd"])
    current_production = float(latest["production_kbd"])
    current_refinery = float(latest["refinery_intake_kbd"])
    current_exports = float(latest.get("exports_kbd", 0.0) or 0.0)
    other = float(model_cfg.get("other_uses_and_statistical_difference_kbd", 0.0))

    horizon = int(forecast_cfg.get("horizon_months", 12))
    simulations = int(forecast_cfg.get("simulations", 5000))
    seed = int(forecast_cfg.get("random_seed", 42))
    central_floor = float(model_cfg["central_floor_mmbbl"])
    percentiles = list(map(float, forecast_cfg.get("percentiles", [5, 25, 50, 75, 95])))
    required_percentiles = {5.0, 25.0, 50.0, 75.0, 95.0}
    if not required_percentiles.issubset(set(percentiles)):
        raise MonitorError("forecast.percentiles deve incluir 5, 25, 50, 75 e 95.")

    scenarios_cfg = forecast_cfg.get("scenarios", {})
    if not scenarios_cfg:
        raise MonitorError("Nenhum cenário de projeção foi definido em forecast.scenarios.")

    scenario_names = list(scenarios_cfg)
    probabilities = np.asarray([float(scenarios_cfg[name].get("probability", 0.0)) for name in scenario_names], dtype=float)
    if probabilities.sum() <= 0:
        raise MonitorError("As probabilidades dos cenários devem somar um valor positivo.")
    probabilities = probabilities / probabilities.sum()

    paths: dict[str, dict[str, np.ndarray]] = {}
    for name, scenario in scenarios_cfg.items():
        months_to_target = int(scenario.get("months_to_target", 6))
        paths[name] = {
            "imports": linear_transition(current_imports, float(scenario.get("target_imports_kbd", current_imports)), months_to_target, horizon),
            "refinery": linear_transition(current_refinery, float(scenario.get("target_refinery_intake_kbd", current_refinery)), months_to_target, horizon),
            "production": linear_transition(current_production, float(scenario.get("target_production_kbd", current_production)), months_to_target, horizon),
            "exports": linear_transition(current_exports, float(scenario.get("target_exports_kbd", current_exports)), months_to_target, horizon),
        }

    shock_cfg = forecast_cfg.get("monthly_shocks_kbd", {})
    imports_sd = float(shock_cfg.get("imports", 300.0))
    refinery_sd = float(shock_cfg.get("refinery_intake", 250.0))
    production_sd = float(shock_cfg.get("production", 80.0))
    exports_sd = float(shock_cfg.get("exports", 15.0))
    other_sd = float(shock_cfg.get("other_uses_statdiff", 0.0))

    future_dates = pd.date_range(latest_date + pd.offsets.MonthBegin(1), periods=horizon, freq="MS")
    month_days = future_dates.days_in_month.to_numpy(dtype=float)
    rng = np.random.default_rng(seed)
    chosen = rng.choice(scenario_names, size=simulations, p=probabilities)

    stock_paths = np.zeros((simulations, horizon), dtype=float)
    change_paths = np.zeros((simulations, horizon), dtype=float)
    below_floor = np.zeros((simulations, horizon), dtype=bool)

    for simulation in range(simulations):
        name = str(chosen[simulation])
        stock = current_stock
        import_shocks = rng.normal(0.0, imports_sd, horizon)
        refinery_shocks = rng.normal(0.0, refinery_sd, horizon)
        production_shocks = rng.normal(0.0, production_sd, horizon)
        export_shocks = rng.normal(0.0, exports_sd, horizon)
        other_shocks = rng.normal(0.0, other_sd, horizon)

        for month in range(horizon):
            imports = max(0.0, paths[name]["imports"][month] + import_shocks[month])
            refinery = max(0.0, paths[name]["refinery"][month] + refinery_shocks[month])
            production = max(0.0, paths[name]["production"][month] + production_shocks[month])
            exports = max(0.0, paths[name]["exports"][month] + export_shocks[month])
            other_month = other + other_shocks[month]
            net_change_kbd = imports + production - refinery - exports - other_month
            monthly_change = net_change_kbd * month_days[month] / 1_000.0
            stock = max(0.0, stock + monthly_change)
            stock_paths[simulation, month] = stock
            change_paths[simulation, month] = monthly_change
            below_floor[simulation, month] = stock <= central_floor

    stock_percentiles = np.percentile(stock_paths, percentiles, axis=0)
    change_percentiles = np.percentile(change_paths, percentiles, axis=0)
    index = {value: idx for idx, value in enumerate(percentiles)}

    result = pd.DataFrame({
        "period": future_dates.strftime("%Y-%m"),
        "date": future_dates,
        "stock_p5_mmbbl": stock_percentiles[index[5.0]],
        "stock_p25_mmbbl": stock_percentiles[index[25.0]],
        "stock_p50_mmbbl": stock_percentiles[index[50.0]],
        "stock_p75_mmbbl": stock_percentiles[index[75.0]],
        "stock_p95_mmbbl": stock_percentiles[index[95.0]],
        "change_p5_mmbbl": change_percentiles[index[5.0]],
        "change_p25_mmbbl": change_percentiles[index[25.0]],
        "change_p50_mmbbl": change_percentiles[index[50.0]],
        "change_p75_mmbbl": change_percentiles[index[75.0]],
        "change_p95_mmbbl": change_percentiles[index[95.0]],
        "prob_below_central_floor_pct": below_floor.mean(axis=0) * 100.0,
        "current_stock_mmbbl": current_stock,
        "central_floor_mmbbl": central_floor,
        "latest_observed_period": str(latest["period"]),
    })
    return result


def forecast_hypotheses_table(forecast_cfg: dict[str, Any]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for name, scenario in forecast_cfg.get("scenarios", {}).items():
        rows.append({
            "scenario": name,
            "probability_pct": float(scenario.get("probability", 0.0)) * 100.0,
            "months_to_target": int(scenario.get("months_to_target", 6)),
            "target_imports_kbd": float(scenario.get("target_imports_kbd", np.nan)),
            "target_refinery_intake_kbd": float(scenario.get("target_refinery_intake_kbd", np.nan)),
            "target_production_kbd": float(scenario.get("target_production_kbd", np.nan)),
            "target_exports_kbd": float(scenario.get("target_exports_kbd", np.nan)),
            "description": str(scenario.get("description", "")),
        })
    return pd.DataFrame(rows)

def build_summary(history: pd.DataFrame, scenarios: pd.DataFrame, cfg: dict[str, Any]) -> dict[str, Any]:
    latest = history.dropna(subset=["imports_kbd", "production_kbd", "refinery_intake_kbd"]).iloc[-1]
    central_floor = float(cfg["model"]["central_floor_mmbbl"])
    current_case = scenarios[
        np.isclose(scenarios["target_imports_kbd"], latest["imports_kbd"])
        & np.isclose(scenarios["refinery_intake_kbd"], latest["refinery_intake_kbd"])
        & np.isclose(scenarios["strategic_floor_mmbbl"], central_floor)
    ]
    current_months = float(current_case.iloc[0]["months_to_floor"]) if not current_case.empty else math.nan
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "latest_period": latest["period"],
        "imports_kbd": round(float(latest["imports_kbd"]), 2),
        "production_kbd": round(float(latest["production_kbd"]), 2),
        "refinery_intake_kbd": round(float(latest["refinery_intake_kbd"]), 2),
        "exports_kbd": round(float(latest.get("exports_kbd", 0.0) or 0.0), 2),
        "implied_stock_change_kbd": round(float(latest["implied_stock_change_kbd"]), 2),
        "estimated_stock_mmbbl": round(float(latest["estimated_stock_mmbbl"]), 2),
        "central_floor_mmbbl": central_floor,
        "months_to_central_floor_current_run_rate": None if math.isinf(current_months) else round(current_months, 2),
        "imports_pct_of_baseline": round(float(latest["imports_vs_baseline_pct"]), 1),
        "warning": "O estoque é estimado. O balanço implícito inclui diferença estatística, instalações não cobertas e conversões de massa para volume.",
    }



def make_charts(history: pd.DataFrame, scenarios: pd.DataFrame, output_dir: Path, central_floor: float) -> list[Path]:
    paths: list[Path] = []
    output_dir.mkdir(parents=True, exist_ok=True)
    plot_frame = history.dropna(subset=["imports_kbd", "production_kbd", "refinery_intake_kbd"]).copy()

    if not plot_frame.empty:
        plot_frame["date"] = pd.to_datetime(plot_frame["period"] + "-01")

        fig, ax = _new_themed_figure(figsize=(11, 5.5))
        ax.plot(plot_frame["date"], plot_frame["imports_kbd"] / 1_000, label="Importações", color=CHART_MEDIAN, linewidth=2.2)
        ax.plot(plot_frame["date"], plot_frame["production_kbd"] / 1_000, label="Produção doméstica", color=CHART_BAND_90, linewidth=2.0)
        ax.plot(plot_frame["date"], plot_frame["refinery_intake_kbd"] / 1_000, label="Processamento", color=CHART_HIST, linewidth=2.0)
        ax.set_title("China: balanço mensal de petróleo cru")
        ax.set_ylabel("Milhões de barris por dia")
        ax.legend(frameon=True, ncol=3)
        _apply_chart_theme(ax)
        fig.tight_layout()
        path = output_dir / "01_balanco_petroleo.png"
        fig.savefig(path, dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
        plt.close(fig)
        paths.append(path)

        stock = plot_frame.dropna(subset=["estimated_stock_mmbbl"])
        if not stock.empty:
            fig, ax = _new_themed_figure(figsize=(11, 5.5))
            ax.plot(stock["date"], stock["estimated_stock_mmbbl"], label="Estoque estimado", color=CHART_MEDIAN, linewidth=2.3)
            ax.axhline(central_floor, linestyle="--", label="Piso estratégico central", color=CHART_ACCENT, linewidth=1.8)
            ax.set_title("China: trajetória implícita dos estoques")
            ax.set_ylabel("Milhões de barris")
            ax.legend(frameon=True)
            _apply_chart_theme(ax)
            fig.tight_layout()
            path = output_dir / "02_estoque_estimado.png"
            fig.savefig(path, dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
            plt.close(fig)
            paths.append(path)

    central = scenarios[np.isclose(scenarios["strategic_floor_mmbbl"], central_floor)].copy()
    if not central.empty:
        central["label"] = central.apply(
            lambda r: f"Imp. {r['target_imports_kbd']/1000:.1f} | Ref. {r['refinery_intake_kbd']/1000:.1f}", axis=1
        )
        central = central.replace([np.inf], np.nan).dropna(subset=["months_to_floor"]).sort_values("months_to_floor")
        fig, ax = _new_themed_figure(figsize=(10, max(5, len(central) * 0.32)))
        ax.barh(central["label"], central["months_to_floor"], color=CHART_BAND_50, edgecolor=CHART_TEXT, linewidth=0.6)
        ax.set_title("Meses até o piso estratégico central")
        ax.set_xlabel("Meses")
        _apply_chart_theme(ax)
        fig.tight_layout()
        path = output_dir / "03_meses_ate_piso.png"
        fig.savefig(path, dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
        plt.close(fig)
        paths.append(path)
    return paths


def make_forecast_charts(history: pd.DataFrame, forecast: pd.DataFrame, output_dir: Path, central_floor: float) -> list[Path]:
    """Gera fan charts e a probabilidade de ruptura do piso estratégico."""
    output_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    if forecast.empty:
        return paths

    observed = history.dropna(subset=["estimated_stock_mmbbl"]).copy()
    observed["date"] = pd.to_datetime(observed["period"] + "-01")
    forecast = forecast.copy()
    forecast["date"] = pd.to_datetime(forecast["date"])

    latest = observed.iloc[-1]
    bridge = pd.DataFrame({
        "date": [latest["date"]],
        "stock_p5_mmbbl": [latest["estimated_stock_mmbbl"]],
        "stock_p25_mmbbl": [latest["estimated_stock_mmbbl"]],
        "stock_p50_mmbbl": [latest["estimated_stock_mmbbl"]],
        "stock_p75_mmbbl": [latest["estimated_stock_mmbbl"]],
        "stock_p95_mmbbl": [latest["estimated_stock_mmbbl"]],
    })
    fan = pd.concat([bridge, forecast], ignore_index=True)

    fig, ax = _new_themed_figure(figsize=(11, 6))
    ax.plot(observed["date"], observed["estimated_stock_mmbbl"], label="Histórico estimado", linewidth=2, color=CHART_HIST)
    ax.plot(fan["date"], fan["stock_p50_mmbbl"], label="Projeção mediana", linewidth=2.2, color=CHART_MEDIAN)
    ax.fill_between(fan["date"], fan["stock_p25_mmbbl"], fan["stock_p75_mmbbl"], alpha=0.35, label="Faixa central 50%", color=CHART_BAND_50)
    ax.fill_between(fan["date"], fan["stock_p5_mmbbl"], fan["stock_p95_mmbbl"], alpha=0.22, label="Faixa ampla 90%", color=CHART_BAND_90)
    ax.axhline(central_floor, linestyle="--", label="Piso estratégico central", color=CHART_ACCENT, linewidth=1.8)
    ax.set_title("China: histórico e projeção das reservas de petróleo")
    ax.set_ylabel("Milhões de barris")
    ax.legend(frameon=True, ncol=2)
    _apply_chart_theme(ax)
    fig.autofmt_xdate()
    fig.tight_layout()
    path = output_dir / "04_reservas_projecao_intervalos.png"
    fig.savefig(path, dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    paths.append(path)

    fig, ax = _new_themed_figure(figsize=(11, 6))
    ax.plot(forecast["date"], forecast["change_p50_mmbbl"], label="Variação mensal mediana", linewidth=2.2, color=CHART_MEDIAN)
    ax.fill_between(forecast["date"], forecast["change_p25_mmbbl"], forecast["change_p75_mmbbl"], alpha=0.35, label="Faixa central 50%", color=CHART_BAND_50)
    ax.fill_between(forecast["date"], forecast["change_p5_mmbbl"], forecast["change_p95_mmbbl"], alpha=0.22, label="Faixa ampla 90%", color=CHART_BAND_90)
    ax.axhline(0, linestyle="--", label="Sem variação", color=CHART_ACCENT, linewidth=1.8)
    ax.set_title("China: projeção da variação mensal das reservas")
    ax.set_ylabel("Milhões de barris por mês")
    ax.legend(frameon=True, ncol=2)
    _apply_chart_theme(ax)
    fig.autofmt_xdate()
    fig.tight_layout()
    path = output_dir / "05_variacao_mensal_intervalos.png"
    fig.savefig(path, dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    paths.append(path)

    fig, ax = _new_themed_figure(figsize=(11, 6))
    ax.plot(forecast["date"], forecast["prob_below_central_floor_pct"], linewidth=2.2, label="Probabilidade acumulada", color=CHART_MEDIAN)
    ax.set_title("China: probabilidade de o estoque ficar abaixo do piso estratégico")
    ax.set_ylabel("Probabilidade (%)")
    ax.set_ylim(0, 100)
    ax.legend(frameon=True)
    _apply_chart_theme(ax)
    fig.autofmt_xdate()
    fig.tight_layout()
    path = output_dir / "06_probabilidade_abaixo_piso.png"
    fig.savefig(path, dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    paths.append(path)
    return paths


def export_excel(
    history: pd.DataFrame,
    scenarios: pd.DataFrame,
    forecast: pd.DataFrame,
    forecast_hypotheses: pd.DataFrame,
    summary: dict[str, Any],
    notes: list[str],
    output_path: Path,
    chart_paths: list[Path] | None = None,
) -> None:
    sources_rows = [
        ["JODI-Oil", "Importações, produção, refinery intake e exportações", "Mensal, por volta do dia 20", "https://www.jodidata.org/oil/database/data-downloads.aspx"],
        ["NBS China", "Produção doméstica e processamento", "Mensal", "https://www.stats.gov.cn/english/PressRelease/"],
        ["GACC", "Importações por quantidade e valor", "Mensal", "https://english.customs.gov.cn/Statistics/Statistics?ColumnId=1"],
        ["FRED/EIA", "Preço spot do Brent", "Diário", "https://fred.stlouisfed.org/series/DCOILBRENTEU"],
        ["EIA", "Âncora para estoque estratégico estimado", "Eventual", "https://www.eia.gov/todayinenergy/detail.php?id=67504"],
    ]
    chart_paths = chart_paths or []
    with pd.ExcelWriter(output_path, engine="xlsxwriter") as writer:
        workbook = writer.book
        title_fmt = workbook.add_format({"bold": True, "font_size": 18, "font_color": "#0F2846"})
        subtitle_fmt = workbook.add_format({"bold": True, "font_size": 11, "font_color": "#467DC3"})
        header_fmt = workbook.add_format({"bold": True, "font_color": "#FFFFFF", "bg_color": "#0F2846", "border": 1})
        number_fmt = workbook.add_format({"num_format": "0.00"})
        pct_fmt = workbook.add_format({"num_format": "0.0%"})
        date_fmt = workbook.add_format({"num_format": "yyyy-mm"})
        warning_fmt = workbook.add_format({"text_wrap": True, "bg_color": "#FFF2CC", "font_color": "#7F6000", "border": 1})

        summary_sheet = workbook.add_worksheet("Resumo")
        writer.sheets["Resumo"] = summary_sheet
        summary_sheet.write("A1", "China Oil Stock Monitor", title_fmt)
        summary_sheet.write("A2", "Histórico, cenários e projeções condicionais das reservas", subtitle_fmt)
        summary_sheet.write("A4", "Indicador", header_fmt)
        summary_sheet.write("B4", "Valor", header_fmt)
        labels = {
            "latest_period": "Último período",
            "imports_kbd": "Importações (kb/d)",
            "production_kbd": "Produção doméstica (kb/d)",
            "refinery_intake_kbd": "Processamento (kb/d)",
            "implied_stock_change_kbd": "Variação implícita do estoque (kb/d)",
            "estimated_stock_mmbbl": "Estoque estimado (milhões bbl)",
            "central_floor_mmbbl": "Piso central (milhões bbl)",
            "months_to_central_floor_current_run_rate": "Meses até o piso no ritmo corrente",
            "imports_pct_of_baseline": "Importações como % da base",
            "forecast_horizon_months": "Horizonte da projeção (meses)",
            "forecast_stock_p50_end_mmbbl": "Estoque mediano no fim da projeção (milhões bbl)",
            "forecast_stock_p5_end_mmbbl": "Limite inferior de 90% no fim (milhões bbl)",
            "forecast_stock_p95_end_mmbbl": "Limite superior de 90% no fim (milhões bbl)",
            "forecast_prob_below_floor_end_pct": "Probabilidade abaixo do piso no fim (%)",
        }
        row = 4
        for key, label in labels.items():
            row += 1
            summary_sheet.write(row - 1, 0, label)
            value = summary.get(key)
            summary_sheet.write(row - 1, 1, value, number_fmt if isinstance(value, (int, float)) else None)
        summary_sheet.merge_range(row + 1, 0, row + 2, 5, summary["warning"], warning_fmt)
        summary_sheet.merge_range(row + 4, 0, row + 5, 5, summary.get("forecast_warning", ""), warning_fmt)
        summary_sheet.set_column("A:A", 54)
        summary_sheet.set_column("B:B", 22)
        summary_sheet.set_column("D:K", 14)

        history.to_excel(writer, sheet_name="Historico", index=False)
        scenarios.to_excel(writer, sheet_name="Cenarios", index=False)
        forecast.to_excel(writer, sheet_name="Projecoes", index=False)
        forecast_hypotheses.to_excel(writer, sheet_name="Hipoteses", index=False)
        pd.DataFrame(sources_rows, columns=["Fonte", "Variáveis", "Frequência", "URL"]).to_excel(writer, sheet_name="Fontes", index=False)
        pd.DataFrame({"log_coleta": notes}).to_excel(writer, sheet_name="Auditoria", index=False)

        for name in ["Historico", "Cenarios", "Projecoes", "Hipoteses", "Fontes", "Auditoria"]:
            sheet = writer.sheets[name]
            sheet.freeze_panes(1, 0)
            sheet.autofilter(0, 0, sheet.dim_rowmax, sheet.dim_colmax)
            sheet.set_row(0, 24, header_fmt)
            sheet.set_column(0, sheet.dim_colmax, 18)
        writer.sheets["Historico"].set_column(0, 0, 11)
        writer.sheets["Historico"].set_column(1, 24, 18)
        writer.sheets["Cenarios"].set_column(0, 20, 19)
        writer.sheets["Projecoes"].set_column(0, 0, 13)
        writer.sheets["Projecoes"].set_column(1, 1, 13, date_fmt)
        writer.sheets["Projecoes"].set_column(2, 14, 20)
        writer.sheets["Hipoteses"].set_column("A:A", 18)
        writer.sheets["Hipoteses"].set_column("B:G", 20)
        writer.sheets["Hipoteses"].set_column("H:H", 55)
        writer.sheets["Fontes"].set_column("A:A", 18)
        writer.sheets["Fontes"].set_column("B:B", 45)
        writer.sheets["Fontes"].set_column("C:C", 25)
        writer.sheets["Fontes"].set_column("D:D", 75)
        writer.sheets["Auditoria"].set_column("A:A", 120)

        # Gráfico editável no Excel: importações e processamento.
        complete = history.dropna(subset=["imports_kbd", "refinery_intake_kbd"])
        if not complete.empty:
            chart = workbook.add_chart({"type": "line"})
            first = history.index[history.index.isin(complete.index)].min() + 1
            last = history.index[history.index.isin(complete.index)].max() + 1
            period_col = history.columns.get_loc("period")
            imports_col = history.columns.get_loc("imports_kbd")
            refinery_col = history.columns.get_loc("refinery_intake_kbd")
            chart.add_series({"name": "Importações", "categories": ["Historico", first, period_col, last, period_col], "values": ["Historico", first, imports_col, last, imports_col]})
            chart.add_series({"name": "Processamento", "categories": ["Historico", first, period_col, last, period_col], "values": ["Historico", first, refinery_col, last, refinery_col]})
            chart.set_title({"name": "Importações e processamento de petróleo"})
            chart.set_y_axis({"name": "kb/d"})
            chart.set_legend({"position": "bottom"})
            summary_sheet.insert_chart("D4", chart, {"x_scale": 1.35, "y_scale": 1.25})

        graphics_sheet = workbook.add_worksheet("Graficos")
        writer.sheets["Graficos"] = graphics_sheet
        graphics_sheet.merge_range("A1:N1", "Gráficos de reservas e projeções", title_fmt)
        graphics_sheet.merge_range("A2:N2", "As bandas são condicionais aos cenários e choques definidos no config.yaml; não são intervalos econométricos estritos.", warning_fmt)
        graphics_sheet.set_column("A:A", 4)
        graphics_sheet.set_column("B:N", 12)
        positions = ["B4", "B34", "B64", "B94", "B124", "B154"]
        for position, path in zip(positions, chart_paths):
            if path.exists():
                graphics_sheet.insert_image(position, str(path), {"x_scale": 0.78, "y_scale": 0.78})

def run_update(config_path: Path, offline: bool = False, force: bool = False) -> dict[str, Any]:
    cfg = load_config(config_path)
    root = project_root_from_config(config_path)
    raw_dir = root / "data" / "raw"
    cache_dir = raw_dir / "cache"
    output_dir = root / cfg["outputs"].get("directory", "output")
    output_dir.mkdir(parents=True, exist_ok=True)
    client = HttpClient(cfg.get("http", {}), cache_dir, offline=offline)

    collected = [
        download_jodi(cfg["sources"]["jodi"], client, raw_dir),
        fetch_nbs_latest(cfg["sources"]["nbs"], client),
        fetch_gacc_latest(cfg["sources"]["gacc"], client),
        fetch_fred_brent(cfg["sources"]["fred"], client, raw_dir),
        load_manual(root / "data" / "manual" / "manual_overrides.csv"),
    ]
    frames = {item.name: item.data for item in collected}
    notes = [note for item in collected for note in item.notes]
    history_raw = merge_sources(frames["jodi"], frames["nbs"], frames["gacc"], frames["manual"], frames["fred"])
    history = calculate_history(history_raw, cfg["model"])
    scenarios = calculate_scenarios(history, cfg["model"])
    forecast_cfg = cfg.get("forecast", {})
    forecast = calculate_forecast_intervals(history, forecast_cfg, cfg["model"])
    hypotheses = forecast_hypotheses_table(forecast_cfg)
    summary = build_summary(history, scenarios, cfg)
    if not forecast.empty:
        last_forecast = forecast.iloc[-1]
        summary.update({
            "forecast_horizon_months": int(len(forecast)),
            "forecast_stock_p50_end_mmbbl": round(float(last_forecast["stock_p50_mmbbl"]), 2),
            "forecast_stock_p5_end_mmbbl": round(float(last_forecast["stock_p5_mmbbl"]), 2),
            "forecast_stock_p95_end_mmbbl": round(float(last_forecast["stock_p95_mmbbl"]), 2),
            "forecast_prob_below_floor_end_pct": round(float(last_forecast["prob_below_central_floor_pct"]), 1),
            "forecast_warning": "As bandas são intervalos condicionais gerados por Monte Carlo com base nos cenários, pesos e choques do config.yaml; não são intervalos econométricos estritos.",
        })

    history.to_csv(output_dir / cfg["outputs"]["history_csv"], index=False)
    scenarios.to_csv(output_dir / cfg["outputs"]["scenarios_csv"], index=False)
    forecast.to_csv(output_dir / cfg["outputs"].get("forecast_csv", "china_oil_forecast_intervals.csv"), index=False)
    hypotheses.to_csv(output_dir / cfg["outputs"].get("forecast_hypotheses_csv", "china_oil_forecast_hypotheses.csv"), index=False)
    with (output_dir / cfg["outputs"]["summary_json"]).open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)

    chart_paths: list[Path] = []
    if cfg["outputs"].get("charts", True):
        chart_paths.extend(make_charts(history, scenarios, output_dir, float(cfg["model"]["central_floor_mmbbl"])))
        chart_paths.extend(make_forecast_charts(history, forecast, output_dir, float(cfg["model"]["central_floor_mmbbl"])))
    export_excel(
        history,
        scenarios,
        forecast,
        hypotheses,
        summary,
        notes,
        output_dir / cfg["outputs"]["excel_filename"],
        chart_paths=chart_paths,
    )
    LOGGER.info("Atualização concluída. Último período: %s", summary["latest_period"])
    return summary


def validate(config_path: Path) -> None:
    cfg = load_config(config_path)
    required = [
        cfg["sources"]["jodi"]["annual_primary_url"],
        cfg["model"]["initial_stock_period"],
        cfg["model"]["initial_stock_mmbbl"],
        cfg["model"]["central_floor_mmbbl"],
    ]
    if any(value is None for value in required):
        raise MonitorError("Configuração incompleta.")
    if float(cfg["model"]["central_floor_mmbbl"]) >= float(cfg["model"]["initial_stock_mmbbl"]):
        raise MonitorError("O piso central deve ser inferior ao estoque inicial.")
    forecast_cfg = cfg.get("forecast", {})
    if int(forecast_cfg.get("horizon_months", 0)) <= 0:
        raise MonitorError("forecast.horizon_months deve ser positivo.")
    if int(forecast_cfg.get("simulations", 0)) < 100:
        raise MonitorError("forecast.simulations deve ser pelo menos 100.")
    probabilities = [float(item.get("probability", 0.0)) for item in forecast_cfg.get("scenarios", {}).values()]
    if not probabilities or sum(probabilities) <= 0:
        raise MonitorError("Defina cenários de projeção com probabilidades positivas.")
    print("Configuração válida.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Monitor mensal de petróleo e estoques da China.")
    sub = parser.add_subparsers(dest="command", required=True)
    update = sub.add_parser("update", help="Baixa dados, calcula estoques e gera relatórios.")
    update.add_argument("--config", default="config.yaml")
    update.add_argument("--offline", action="store_true", help="Usa somente arquivos já armazenados em data/raw.")
    update.add_argument("--force", action="store_true", help="Ignora cache quando possível.")
    check = sub.add_parser("validate", help="Valida o arquivo de configuração.")
    check.add_argument("--config", default="config.yaml")
    return parser


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    args = build_parser().parse_args()
    try:
        config_path = Path(args.config)
        if args.command == "validate":
            validate(config_path)
        else:
            summary = run_update(config_path, offline=args.offline, force=args.force)
            print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0
    except Exception as exc:
        LOGGER.exception("Falha na rotina: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
