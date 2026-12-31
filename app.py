"""South Park forecast dashboard (Streamlit). Renders the snapshot written by dashboard/publish.py.

Data source, first one found:
  * st.secrets["data_url"] or env SPU_DATA_URL: base URL of the snapshot, e.g.
    https://raw.githubusercontent.com/<user>/spu-southpark-forecast/data   (Streamlit Community Cloud)
  * env SPU_DATA_DIR or ../public next to this file                          (on Rougarou)

    cd $SYS && $PY -m streamlit run dashboard/app.py --server.port 8501 --server.address 127.0.0.1
"""
from __future__ import annotations

import json
import re
import os
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

FT = 3.28084
TOL_M, TOL_HIT = 0.0762, 0.80   # SPU success criterion: within +/-0.25 ft (3 in) of observed at least 80% of the time


def err_unit(u: str) -> tuple[str, float]:
    """Unit and factor from metres for small water-level differences (errors): inches with ft, centimetres with m."""
    return ("in", 39.3701) if u == "ft" else ("cm", 100.0)
STAGES = [("prep", "Preprocessing"), ("an", "Nowcast"), ("fc", "Forecast"), ("pp", "Products")]
# in order along the river, from Elliott Bay upstream
STATIONS = [("Seattle_bay", "1 · Elliott Bay, Seattle (NOAA 9447130), the ocean end"),
            ("SouthPark_PumpStation", "2 · South Park pump station, 640 S Riverside Dr (no gauge here; nearby gauges shown)"),
            ("USGS_12113415", "3 · Duwamish at E Marginal Way Bridge, South Park (USGS 12113415), 1.5 km upstream of the pump station"),
            ("USGS_12113390", "4 · Duwamish at Golf Course, Tukwila (USGS 12113390)"),
            ("USGS_12113344", "5 · Green River at 200th St, Kent (USGS 12113344), the upstream end of the tide")]
# data: observations as dark points, models as solid Okabe-Ito lines (nowcast blue, forecast vermillion)
# thresholds: NWS/AHPS flood-category colours (action yellow, minor orange, moderate red, major purple), pale bands
C = dict(obs="#1d1d1f", an="#0072B2", fc="#D55E00", minor="#FF9900", major="#CC33FF", street="#CC79A7",
         green="#34c759", blue="#0a84ff", orange="#ff9f0a", red="#ff3b30", gray="#8e8e93")
NWS = {"action": "#FFD700", "minor": "#FF9900", "moderate": "#FF0000", "major": "#CC33FF", "streets flood (SPU log)": "#CC79A7"}
MAP = getattr(go, "Scattermap", None) or go.Scattermapbox      # plotly >= 6 renamed the map traces
MAPKEY = "map" if hasattr(go, "Scattermap") else "mapbox"
XUTC = dict(title=dict(text="UTC", font=dict(size=11)), hoverformat="%a %b %d %H:%M UTC", gridcolor="#f2f2f7")   # model and obs times are UTC
TZ = "America/Los_Angeles"   # local zone for the UTC / Pacific switch (replaced by the configured zone once status.json is read)


def _times(x) -> pd.Series | None:
    """x as datetimes when it is a time axis (datetime64, Timestamps or ISO strings), else None."""
    if x is None or len(x) == 0:
        return None
    a = pd.Series(np.asarray(x, dtype=object) if not isinstance(x, np.ndarray) else x)
    if np.issubdtype(a.dtype, np.datetime64):
        return pd.to_datetime(a)
    v = a.dropna()
    if not len(v):
        return None
    if isinstance(v.iloc[0], (pd.Timestamp, np.datetime64, datetime)) or (isinstance(v.iloc[0], str) and re.match(r"\d{4}-\d\d-\d\d", v.iloc[0])):
        t = pd.to_datetime(a, errors="coerce")
        return t if t.notna().any() else None
    return None


def _shift(v, tz):
    """One UTC time (shape or annotation position) to local wall-clock time; anything else unchanged."""
    t = _times([v]) if v is not None and not isinstance(v, (int, float)) else None
    return v if t is None or pd.isna(t.iloc[0]) else t.iloc[0].tz_localize("UTC").tz_convert(tz).tz_localize(None)


def to_local(fig: go.Figure, tz: str) -> str | None:
    """Move every UTC time on the figure (traces, shapes, annotations, hover text) to local wall-clock time.
    Returns the zone label (e.g. 'PST' or 'PST/PDT') or None if the figure has no time axis."""
    zones = set()
    for tr in fig.data:
        t = _times(getattr(tr, "x", None))
        if t is None:
            continue
        lt = t.dt.tz_localize("UTC").dt.tz_convert(tz)
        zones |= set(lt.dropna().dt.strftime("%Z"))
        tr.x = lt.dt.tz_localize(None).values
        if getattr(tr, "hovertemplate", None):
            tr.hovertemplate = tr.hovertemplate.replace(" UTC", "")
    if not zones:
        return None
    for sh in fig.layout.shapes or []:
        if str(sh.xref or "x").startswith("x") and "domain" not in str(sh.xref or ""):
            sh.x0, sh.x1 = _shift(sh.x0, tz), _shift(sh.x1, tz)
    for an in fig.layout.annotations or []:
        if str(an.xref or "x").startswith("x") and "domain" not in str(an.xref or ""):
            an.x = _shift(an.x, tz)
    lab = "/".join(sorted(zones))
    fig.update_xaxes(title_text=lab, hoverformat=f"%a %b %d %H:%M {lab}")
    return lab


def fig_table(fig: go.Figure, tlab: str) -> pd.DataFrame:
    """The time series of a figure as one table: a time column and one column per trace (ensemble bands as low/high)."""
    ytitle = fig.layout.yaxis.title.text if fig.layout.yaxis and fig.layout.yaxis.title else ""
    cols = {}
    for i, tr in enumerate(fig.data):
        t, y = _times(getattr(tr, "x", None)), getattr(tr, "y", None)
        if t is None or y is None:
            continue
        name = str(tr.name or f"series {i + 1}") + (f" [{ytitle}]" if ytitle else "")
        y = pd.to_numeric(pd.Series(np.asarray(y, dtype=object)), errors="coerce")
        if getattr(tr, "fill", None) == "toself":                      # band drawn as high edge, then low edge reversed
            n = len(t) // 2
            parts = {name + " high": (t[:n], y[:n]), name + " low": (t[n:][::-1], y[n:][::-1])}
        else:
            parts = {name: (t, y)}
        for nm, (tt, yy) in parts.items():
            sr = pd.Series(yy.values, index=pd.DatetimeIndex(tt.values)).dropna()
            if len(sr):
                while nm in cols:
                    nm += " "
                cols[nm] = sr[~sr.index.duplicated()]
    if not cols:
        return pd.DataFrame()
    df = pd.DataFrame(cols).sort_index().round(3)
    df.index.name = f"time ({tlab})"
    return df.reset_index()


def short_col(c: str) -> str:
    """Compact table header: unit and explanations dropped (they go to the caption and the hover text)."""
    c = re.sub(r"\s*\[[^\]]*\]$", "", str(c))
    m = re.match(r"(Upstream|Downstream) gauge: (USGS|NOAA)[^(]*\((\d+)\)", c)
    if m:
        return f"{m[1]} {m[2]} {m[3]}"
    m = re.match(r".*?(\S+) 10–90% range (high|low)$", c)                       # ensemble band edges, e.g. 'P-ETSS high'
    if m:
        return f"{m[1]} {m[2]}"
    m = re.match(r"\w{3} (\w{3} \d\d), (\d\d:\d\d) \w+ \((\d\dz)\)", c)        # cycle name, e.g. 'Sat Nov 28, 16:00 PST (00z)'
    if m:
        return f"{m[1]} {m[2]} ({m[3]})"
    c = re.sub(r"\s*\([^)]*\)", "", c).strip()
    return c if len(c) <= 24 else c[:23] + "…"


def show_fig(fig: go.Figure, key: str, table: bool = True, config: dict | None = None, start=None):
    """Draw a figure in the selected time zone; with table=True a Chart / Table switch, the table downloadable as CSV.
    ``start`` (UTC): the table starts there, i.e. at the forecast cycle time; the chart keeps its full range."""
    local = st.session_state.get("tzmode", "Pacific") == "Pacific"
    lab = (to_local(fig, TZ) if local else None) or "UTC"
    ly = fig.layout.legend.y if fig.layout.legend else None
    if ly is not None and ly < 0:   # legend under the plot: keep it clear of the dates and the time-zone axis title
        fig.update_layout(legend=dict(y=min(ly, -0.24), yanchor="top"))
    if fig.layout.margin and (fig.layout.margin.l or 0) < 55:   # room for the y tick labels and the axis title side by side
        fig.update_layout(margin=dict(l=60))
    fig.update_yaxes(automargin=True, title_standoff=6)
    view = (st.segmented_control("Show as", ["Chart", "Table"], default="Chart", key=f"tv_{key}", label_visibility="collapsed")
            or "Chart") if table else "Chart"
    if view == "Table":
        df = fig_table(fig, lab)
        if start is not None and not df.empty:
            t0 = pd.Timestamp(start)
            t0 = t0.tz_localize("UTC").tz_convert(TZ).tz_localize(None) if lab != "UTC" else t0
            df = df[df.iloc[:, 0] >= t0]
            st.caption(f"From the forecast cycle time, {t0:%a %b %d %H:%M} {lab}.")
        if df.empty:
            st.caption("No time series to tabulate.")
        else:
            full = df                                                   # the CSV keeps the full column names
            names, seen = {}, set()
            for c in df.columns[1:]:
                n = short_col(c)
                while n in seen:
                    n += " "
                seen.add(n)
                names[c] = n
            yt = fig.layout.yaxis.title.text if fig.layout.yaxis and fig.layout.yaxis.title and fig.layout.yaxis.title.text else ""
            df = df.rename(columns=names)
            colcfg = {n: st.column_config.NumberColumn(n, help=c, format="%.2f") for c, n in names.items()}
            colcfg[df.columns[0]] = st.column_config.DatetimeColumn(df.columns[0], format="YYYY-MM-DD HH:mm")
            if yt:
                st.caption(f"Values in {yt}. Hover a column header for its full name.")
            meta = fig.layout.meta if isinstance(fig.layout.meta, dict) else {}
            bands = sorted(meta.get("bands") or [], key=lambda b: b[1])
            if bands:   # shade each value by the highest threshold it reaches (colours as on the chart)
                def tint(v):
                    hit = [b for b in bands if pd.notna(v) and v >= b[1]]
                    if not hit:
                        return ""
                    h = hit[-1][2].lstrip("#")
                    return f"background-color: rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},0.35)"
                st.caption("Shaded where the level reaches a threshold: " + " · ".join(f"{lab} ≥ {v:.2f}" for lab, v, _ in bands) + ".")
                st.dataframe(df.style.map(tint, subset=df.columns[1:]).format(precision=2, subset=df.columns[1:]),
                             hide_index=True, width="stretch", height=min(420, 38 + 35 * len(df)), column_config=colcfg)
            else:
                st.dataframe(df, hide_index=True, width="stretch", height=min(420, 38 + 35 * len(df)), column_config=colcfg)
            st.download_button("Download CSV", full.to_csv(index=False).encode(), file_name=f"{re.sub(r'[^A-Za-z0-9_-]+', '_', key)}.csv",
                               mime="text/csv", key=f"dl_{key}")
    else:
        st.plotly_chart(fig, width="stretch", config=config or dict(displaylogo=False), key=f"pc_{key}")
FONT = "-apple-system, BlinkMacSystemFont, 'SF Pro Text', 'Helvetica Neue', Inter, sans-serif"

st.set_page_config(page_title="SPU Flood Forecast System", page_icon="🌊", layout="wide", initial_sidebar_state="collapsed")
st.markdown(f"""<style>
html, body, .stApp, .stMarkdown, p, h1, h2, h3, label, input, button, table, .stCaption {{ font-family: {FONT}; }}
span[data-testid="stIconMaterial"], .material-symbols-rounded, [class*="material-symbols"] {{ font-family: "Material Symbols Rounded" !important; }}
.stApp {{ background: #f5f5f7; }}
.block-container {{ padding-top: 1.4rem; padding-bottom: 3rem; max-width: 1440px; }}
h1, h2 {{ letter-spacing: -0.02em; color: #1d1d1f; font-weight: 600; }} h1 {{ font-size: 30px; }} h2 {{ font-size: 20px; }}
.card {{ background: #fff; border-radius: 18px; padding: 16px 20px; box-shadow: 0 1px 2px rgba(0,0,0,.04), 0 10px 30px rgba(0,0,0,.05); margin-bottom: 14px; }}
.k {{ font-size: 12.5px; color: #6e6e73; }} .v {{ font-size: 30px; font-weight: 600; letter-spacing: -0.03em; color: #1d1d1f; line-height: 1.15; }}
.s {{ font-size: 12px; color: #86868b; }}
.pill {{ display: inline-flex; align-items: center; gap: 6px; padding: 3px 10px; border-radius: 999px; font-size: 12px; font-weight: 500; }}
.dot {{ width: 8px; height: 8px; border-radius: 50%; display: inline-block; }}
.steps {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 8px; }}
.step {{ background: #f5f5f7; border-radius: 12px; padding: 10px 12px; min-height: 64px; }}
.step .n {{ font-size: 12px; color: #6e6e73; }} .step .t {{ margin: 3px 0 4px; }}
.bar {{ height: 6px; background: #e5e5ea; border-radius: 3px; overflow: hidden; margin-top: 6px; }} .bar > i {{ display: block; height: 100%; background: #0a84ff; border-radius: 3px; }}
.tiles {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; margin-bottom: 14px; }} .tiles .card {{ margin: 0; }}
@media (max-width: 900px) {{ .tiles {{ grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px; }} }}
.steplist {{ margin-top: 6px; border-top: 1px solid #e5e5ea; padding-top: 5px; display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); column-gap: 12px; }}
.steplist .sr {{ display: flex; justify-content: space-between; gap: 6px; font-size: 11px; color: #6e6e73; line-height: 1.55; font-variant-numeric: tabular-nums; white-space: nowrap; }} .steplist .sr span:first-child {{ overflow: hidden; text-overflow: ellipsis; }} .steplist .sr span:first-child::first-letter {{ color: #34c759; }}
.cycle-title {{ font-size: 17px; font-weight: 600; letter-spacing: -0.02em; }} .cycle-sub {{ font-size: 12.5px; color: #6e6e73; }}
/* phones and narrow windows: Streamlit already stacks columns below 640 px; tighten everything else */
@media (max-width: 900px) {{ .steps {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }} }}
@media (max-width: 640px) {{
  .block-container {{ padding: 3.4rem 0.9rem 2rem !important; }}
  h1 {{ font-size: 23px !important; line-height: 1.15; }} h2 {{ font-size: 17px !important; }}
  .card {{ padding: 12px 14px; border-radius: 14px; }}
  .v {{ font-size: 24px; }} .cycle-title {{ font-size: 15px; }} .cycle-sub {{ font-size: 12px; }}
  .step {{ padding: 8px 10px; min-height: 0; }}
  div[data-baseweb="tab-list"] {{ overflow-x: auto; scrollbar-width: none; }}
  div[data-baseweb="tab"] {{ padding-left: 8px !important; padding-right: 8px !important; }}
  .stPlotlyChart {{ margin-left: -6px; margin-right: -6px; }}
}}
@media (max-width: 640px) {{ .steplist {{ grid-template-columns: 1fr; }} }}
@media (max-width: 380px) {{ .steps {{ grid-template-columns: 1fr; }} }}
div[data-testid="stSidebar"], div[data-testid="stSidebarCollapsedControl"], button[data-testid="stExpandSidebarButton"] {{ display: none; }}
div[data-testid="stRadio"] label p, div[data-testid="stCheckbox"] label p {{ font-size: 13px; }}
.maplibregl-ctrl-attrib, .mapboxgl-ctrl-attrib {{ font-size: 9px !important; line-height: 1.2 !important; padding: 0 4px !important; opacity: .7; }}
.maplibregl-ctrl-attrib-button, .mapboxgl-ctrl-attrib-button {{ transform: scale(.7); }}
</style>""", unsafe_allow_html=True)


# ------------------------------------------------------------------ snapshot access
DEFAULT_URL = "https://raw.githubusercontent.com/akhalid-twi/SPU-SFINCS-Flood-Forecast-System/data"


def _source() -> tuple[str | None, Path | None]:
    """Snapshot location: secret/env URL, else a local folder that has a snapshot, else the public data branch."""
    url = None
    try:
        url = st.secrets.get("data_url")
    except Exception:
        pass
    url = url or os.environ.get("SPU_DATA_URL")
    if url:
        return url.rstrip("/"), None
    d = Path(os.environ.get("SPU_DATA_DIR") or Path(__file__).resolve().parents[1] / "public")
    if (d / "status.json").exists():
        return None, d
    return DEFAULT_URL, None


URL, DIR = _source()


VER = ""        # snapshot version (status.json "updated")
MANIFEST = {}   # {path: content hash} from manifest.json: a file is re-downloaded only when its own hash changes


class _Missing(Exception):
    pass


def _key(path: str) -> str:
    """Cache key of a snapshot file: status.json once a minute (plus the session's Refresh now count), others their
    manifest hash; without a manifest the snapshot version (archived cycles older than a day never change)."""
    if path == "status.json":
        return f"{int(time.time() // 60)}.{st.session_state.get('nonce', 0)}"
    if path in MANIFEST:
        return MANIFEST[path]
    if path.startswith("archive/") and path != "archive/index.json":
        t0 = pd.to_datetime(Path(path).stem, format="%Y%m%dT%H", errors="coerce")
        if pd.notna(t0) and t0 < pd.Timestamp.utcnow().tz_localize(None) - pd.Timedelta("1D"):
            return "fixed"
    return VER


def fetch(path: str, binary: bool = False):
    """One snapshot file as text (or bytes); None if missing or unreachable (failures are not cached)."""
    if MANIFEST and path not in MANIFEST and path not in ("status.json", "manifest.json"):
        return None
    try:
        return _fetch(path, binary, _key(path))
    except (requests.RequestException, OSError, _Missing):
        return None


def _get(path: str, binary: bool, ver: str):
    """Plain read of one snapshot file; raises on any failure so that nothing is cached for it."""
    if URL:
        r = requests.get(f"{URL}/{path}", params={"v": ver}, timeout=30)   # query string defeats CDN caching
        if r.status_code != 200:
            raise _Missing(f"{path}: HTTP {r.status_code}")
        return r.content if binary else r.text
    f = DIR / path
    if not f.exists():
        raise _Missing(path)
    return f.read_bytes() if binary else f.read_text(encoding="utf-8", errors="ignore")


@st.cache_data(ttl=86400, max_entries=600, show_spinner=False)
def _fetch(path: str, binary: bool, ver: str):
    return _get(path, binary, ver)


@st.cache_data(ttl=86400, max_entries=10, show_spinner=False)
def _fetch_big(path: str, ver: str):
    return _get(path, False, ver)


def fetch_report(path: str):
    """A multi-MB report page, on its own small cache so it cannot crowd out the rest."""
    if MANIFEST and path not in MANIFEST:
        return None
    try:
        return _fetch_big(path, _key(path))
    except (requests.RequestException, OSError, _Missing):
        return None


def pmap(fn, items, workers: int = 12) -> list:
    """fn over items in threads that carry this script run's context, so the cached fetches work in them."""
    from concurrent.futures import ThreadPoolExecutor
    from streamlit.runtime.scriptrunner import add_script_run_ctx, get_script_run_ctx
    ctx = get_script_run_ctx()
    with ThreadPoolExecutor(workers, initializer=lambda: add_script_run_ctx(threading.current_thread(), ctx)) as ex:
        return list(ex.map(fn, items))


RECORD = {}   # t0 -> set it is shown from (filled by record_cycles)


def record_cycles(sets: dict, recent: list) -> list:
    """The dashboard's one record, newest first: the GPU baseline rerun (NOAA tide + STOFS surge) up to its last cycle,
    then the live cycles after it. Live cycles inside the baseline period (CPU, STOFS tide) are left out."""
    key = lambda t: f"{pd.Timestamp(t):%Y-%m-%dT%H}"
    base = sorted(key(t) for t in sets.get("baseline", []))
    live = sorted(set(key(t) for t in sets.get("live", [])) | set(key(t) for t in recent))
    cut = base[-1] if base else ""
    RECORD.clear()
    RECORD.update({t: "baseline" for t in base})
    RECORD.update({t: "live" for t in live if t > cut})
    return sorted(RECORD, reverse=True)


def archive_cycle(set_: str, t0: str):
    return fetch_json(f"archive/{set_}/{t0}.json")


def fetch_json(path):
    t = fetch(path)
    return json.loads(t) if t else None


def fetch_csv(path):
    from io import StringIO
    t = fetch(path)
    return pd.read_csv(StringIO(t)) if t else None


# live observations, fetched by the app itself so the observed line keeps growing after the snapshot was made
LIVE_OBS = {"Seattle_bay": ("coops", "9447130"), "USGS_12113415": ("usgs", "12113415"),
            "USGS_12113390": ("usgs", "12113390"), "USGS_12113344": ("usgs", "12113344")}


@st.cache_data(ttl=86400, show_spinner=False)
def usgs_datum_ft(site: str) -> float:
    """Gage datum [ft NAVD88] from the NWIS site record; raises if it is not NAVD88 or blank (caller: no observations)."""
    t = requests.get("https://waterservices.usgs.gov/nwis/site/", params=dict(format="rdb", sites=site, siteOutput="expanded"), timeout=30).text
    rows = [ln.split("	") for ln in t.splitlines() if ln and not ln.startswith("#")]
    rec = dict(zip(rows[0], rows[2]))
    if rec.get("alt_datum_cd") != "NAVD88":
        raise ValueError(f"USGS {site} datum not NAVD88")
    if not str(rec.get("alt_va", "")).strip():
        raise ValueError(f"USGS {site} has no gage datum")
    return float(rec["alt_va"])


@st.cache_data(ttl=300, show_spinner=False)
def live_obs(name: str, t0: str, t1: str) -> pd.Series:
    """Observed water level [m NAVD88] over [t0, t1] UTC from NOAA CO-OPS or USGS NWIS; empty on any failure."""
    src = LIVE_OBS.get(name)
    if not src:
        return pd.Series(dtype=float)
    a, b = pd.Timestamp(t0), pd.Timestamp(t1)
    try:
        if src[0] == "coops":
            parts = []
            for s0 in pd.date_range(a, b, freq="30D"):            # CO-OPS serves 6-min data 31 days at a time
                e0 = min(s0 + pd.Timedelta("30D"), b)
                base = dict(product="water_level", datum="NAVD", units="metric", time_zone="gmt", format="json", application="spu_flood_dashboard",
                            station=src[1], begin_date=f"{s0:%Y%m%d %H:%M}")
                d = requests.get("https://api.tidesandcurrents.noaa.gov/api/prod/datagetter", timeout=30, params={**base, "end_date": f"{e0:%Y%m%d %H:%M}"}).json()
                if "data" not in d:   # CO-OPS sometimes rejects begin/end queries while begin_date + range (hours) works
                    d = requests.get("https://api.tidesandcurrents.noaa.gov/api/prod/datagetter", timeout=30,
                                     params={**base, "range": max(1, int(np.ceil((e0 - s0) / pd.Timedelta(hours=1))))}).json()
                parts.append(pd.Series({pd.Timestamp(r["t"]): float(r["v"]) for r in d.get("data", []) if r.get("v") not in ("", None)}, dtype=float))
            out = pd.concat(parts) if parts else pd.Series(dtype=float)
            return out[~out.index.duplicated()].sort_index()
        datum = usgs_datum_ft(src[1])
        d = requests.get("https://waterservices.usgs.gov/nwis/iv/", timeout=60, params=dict(
            format="json", sites=src[1], parameterCd="00065", startDT=f"{a:%Y-%m-%dT%H:%MZ}", endDT=f"{b:%Y-%m-%dT%H:%MZ}")).json()
        tsr = d["value"]["timeSeries"]
        if not tsr:
            return pd.Series(dtype=float)
        nod = float(tsr[0]["variable"]["noDataValue"])
        return pd.Series({pd.Timestamp(r["dateTime"]).tz_convert("UTC").tz_localize(None): (float(r["value"]) + datum) * 0.3048
                          for r in tsr[0]["values"][0]["value"] if float(r["value"]) != nod}, dtype=float).sort_index()
    except Exception:
        return pd.Series(dtype=float)


@st.cache_data(ttl=600, show_spinner=False)
def kbfi_obs(t0: str, t1: str) -> pd.DataFrame:
    """Boeing Field (NWS KBFI) observations: wind [m/s], direction [deg from], pressure [hPa], 3-h rain [mm]; UTC."""
    try:
        r = requests.get("https://api.weather.gov/stations/KBFI/observations", timeout=30,
                         params={"start": pd.Timestamp(t0).strftime("%Y-%m-%dT%H:%M:%SZ"), "end": pd.Timestamp(t1).strftime("%Y-%m-%dT%H:%M:%SZ")},
                         headers={"User-Agent": "spu-flood-dashboard (akhalid@thewaterinstitute.org)", "Accept": "application/geo+json"}).json()
    except Exception:
        return pd.DataFrame()

    def g(p, k):
        return (p.get(k) or {}).get("value")

    rows = []
    for f in r.get("features", []):
        p = f["properties"]
        ws, pr = g(p, "windSpeed"), g(p, "barometricPressure")
        rows.append({"t": pd.Timestamp(p["timestamp"]).tz_convert("UTC").tz_localize(None),
                     "wind_ms": None if ws is None else ws / 3.6, "wind_dir": g(p, "windDirection"),
                     "pressure_hpa": None if pr is None else pr / 100, "rain3h_mm": g(p, "precipitationLast3Hours")})
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).set_index("t").sort_index().apply(pd.to_numeric, errors="coerce")


def met_skill(model: pd.Series, obs: pd.Series, circular: bool = False, speed=None) -> dict:
    o = obs.dropna().resample("1h").first() if circular else obs.dropna().resample("1h").mean()
    pair = pd.concat({"m": model, "o": o}, axis=1).dropna()
    if speed is not None:
        pair = pair[speed.reindex(pair.index).fillna(0) >= 2]
    if len(pair) < 6:
        return {}
    e = pair.m - pair.o
    if circular:
        e = (e + 180) % 360 - 180
        return {"n": len(pair), "mae": float(e.abs().mean())}
    return {"n": len(pair), "bias": float(e.mean()), "rmse": float(np.sqrt((e ** 2).mean())), "r": float(pair.m.corr(pair.o))}


def met_fig(frc, obs, key, title, ytitle, t0, obs_col=None, bars=False, obs_rate=False):
    fig = go.Figure()
    for run, label, col in (("nowcast", "Nowcast (HRRR analyses)", C["an"]), ("forecast", "Forecast (HRRR, GFS)", C["fc"])):
        m = ts(frc.get(run, {}).get(key))
        if not len(m):
            continue
        if bars:
            fig.add_trace(go.Bar(x=m.index, y=m.values, name=label, marker_color=col, opacity=0.55, width=3600e3))
            continue
        if key == "wind_ms":
            d = ts(frc.get(run, {}).get("wind_dir")).reindex(m.index)
            txt = [f"{v:.1f} m/s from {int(x)}°" if pd.notna(x) else f"{v:.1f} m/s" for v, x in zip(m.values, d.values)]
            fig.add_trace(go.Scatter(x=m.index, y=m.values, name=label, mode="lines", line=dict(color=col, width=2), text=txt, hovertemplate="%{text}"))
        else:
            fig.add_trace(go.Scatter(x=m.index, y=m.values, name=label, mode="lines", line=dict(color=col, width=2)))
    if obs_col is not None and len(obs) and obs_col in obs and obs[obs_col].notna().any():
        o = obs[obs_col].dropna()
        if obs_rate:   # 3-h total -> mean rate over those 3 hours
            # step line over the 3 hours each report covers, drawn on top of the model bars
            ob3 = (o / 3.0).sort_index()
            fig.add_trace(go.Scatter(x=ob3.index - pd.Timedelta("3h"), y=ob3.values, name="Observed, KBFI (3-h mean rate)", mode="lines",
                                     line=dict(color=C["obs"], width=2.2, shape="hv")))
        else:
            fig.add_trace(go.Scatter(x=o.index, y=o.values, name="Observed, KBFI", mode="lines+markers",
                                     line=dict(color=C["obs"], width=1.6), marker=dict(color=C["obs"], size=3.5)))
    fig.add_vline(x=pd.Timestamp(t0), line=dict(color="#8e8e93", dash="dot", width=1))
    fig.update_layout(title=dict(text=title, font=dict(size=15), x=0, xanchor="left", y=0.98, yanchor="top"), height=280, barmode="overlay",
                      margin=dict(l=10, r=20, t=70, b=10), paper_bgcolor="white", plot_bgcolor="white", hovermode="x unified",
                      legend=dict(orientation="h", y=1.08, yanchor="bottom", x=0, font=dict(size=12)),
                      yaxis=dict(title=ytitle, gridcolor="#f2f2f7", zeroline=False), xaxis=XUTC,
                      font=dict(family=FONT, color="#1d1d1f"))
    return fig


def met_section(ser: dict, t0):
    frc = ser.get("forcing") or {}
    st.markdown("## Weather")
    if not frc.get("nowcast") and not frc.get("forecast"):
        st.caption("Weather forcing appears here once the publisher on Rougarou has been updated.")
        return
    starts = [ts(frc.get(k, {}).get("wind_ms")).index.min() for k in ("nowcast", "forecast") if frc.get(k, {}).get("wind_ms")]
    a = min([x for x in starts if pd.notna(x)] + [pd.Timestamp(t0) - pd.Timedelta(days=3)])
    b = min(pd.Timestamp.utcnow().tz_localize(None), pd.Timestamp(t0) + pd.Timedelta(days=7))
    obs = kbfi_obs(str(a.floor("1h")), str(b.floor("10min")))
    st.caption("What the model was driven by at Boeing Field (nowcast: HRRR analyses; forecast: HRRR to 48 h, then GFS), against what the "
               "Boeing Field weather station (NWS KBFI, about 2 km from the pump station) measured, fetched live. Station rain is reported as 3-hour totals.")
    cfg_ = dict(displaylogo=False)
    show_fig(met_fig(frc, obs, "wind_ms", "Wind speed at Boeing Field (hover for direction)", "m/s", t0, "wind_ms"), "weather_wind", config=cfg_, start=t0)
    show_fig(met_fig(frc, obs, "pressure_hpa", "Mean sea level pressure at Boeing Field", "hPa", t0, "pressure_hpa"), "weather_pressure", config=cfg_, start=t0)
    show_fig(met_fig(frc, obs, "rain_mmh", "Rain at Boeing Field", "mm/h", t0, "rain3h_mm", bars=True, obs_rate=True), "weather_rain", config=cfg_, start=t0)
    rows = []
    for run, label in (("nowcast", "Nowcast"), ("forecast", "Forecast (elapsed part)")):
        f = frc.get(run, {})
        if not f or obs.empty:
            continue
        ws, wd, pr = ts(f.get("wind_ms")), ts(f.get("wind_dir")), ts(f.get("pressure_hpa"))
        sp = met_skill(ws, obs["wind_ms"]) if "wind_ms" in obs else {}
        di = met_skill(wd, obs["wind_dir"], circular=True, speed=obs["wind_ms"].dropna().resample("1h").mean()) if "wind_dir" in obs else {}
        pp = met_skill(pr, obs["pressure_hpa"]) if "pressure_hpa" in obs else {}
        rr = {}
        if "rain3h_mm" in obs and f.get("rain_mmh"):
            o3 = obs["rain3h_mm"].dropna()
            m3 = ts(f.get("rain_mmh")).resample("1h").mean().rolling("3h").sum()
            m3 = m3.reindex(o3.index, method="nearest", tolerance=pd.Timedelta("40min")).dropna()
            if len(m3):
                rr = {"model": float(m3.sum()), "obs": float(o3.reindex(m3.index).sum())}

        def fmt(d, k, nd=1):
            if k not in d:
                return "—"
            return f"{d[k]:+.{nd}f}" if k == "bias" else (f"{d[k]:.2f}" if k == "r" else f"{d[k]:.{nd}f}")

        rows.append({"run": label, "hours": sp.get("n", pp.get("n", 0)),
                     "wind bias m/s": fmt(sp, "bias"), "wind RMSE m/s": fmt(sp, "rmse"), "wind r": fmt(sp, "r"),
                     "direction error °": fmt(di, "mae", 0), "pressure bias hPa": fmt(pp, "bias"), "pressure RMSE hPa": fmt(pp, "rmse"),
                     "rain model / obs mm": f"{rr['model']:.1f} / {rr['obs']:.1f}" if rr else "—"})
    if rows:
        st.markdown("**Weather skill against Boeing Field**")
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.caption("Bias = model minus observed. Direction error is the mean angle between model and observed wind when the observed wind "
                   "is 2 m/s or more. Rain compares 3-hour totals at the times the station reported them.")


def observed_now(ser: dict, name: str, t0) -> pd.Series:
    """Snapshot observations joined with live ones up to now (live wins where both exist)."""
    snap = ts(ser.get("observed", {}).get(name))
    starts = [ts(ser.get(k, {}).get(name)).index.min() for k in ("catchup", "forecast") if ser.get(k, {}).get(name)]
    a = min([x for x in starts if pd.notna(x)] + [pd.Timestamp(t0) - pd.Timedelta(days=3)])
    b = min(pd.Timestamp.utcnow().tz_localize(None), pd.Timestamp(t0) + pd.Timedelta(days=7)).floor("5min")
    live = live_obs(name, str(a.floor("1h")), str(b))
    if live.empty:
        return snap
    live = live.resample("15min").mean().dropna()
    if snap.empty:
        return live
    out = pd.concat([snap[snap.index < live.index.min()], live])
    return out[~out.index.duplicated(keep="last")]


SPINUP = pd.Timedelta("24h")   # first part of a cold-started nowcast: the river is still filling or draining


def spun_up(m: pd.Series) -> pd.Series:
    """A nowcast without its spin-up. Cold starts run 72 h (warm continuations 6-12 h), so a nowcast longer than
    30 h is a cold start and its first 24 h are dropped."""
    if len(m) and m.index.max() - m.index.min() > pd.Timedelta("30h"):
        return m[m.index >= m.index.min() + SPINUP]
    return m


def ts(points) -> pd.Series:
    if not points:
        return pd.Series(dtype=float, index=pd.DatetimeIndex([]))
    s = pd.Series({pd.Timestamp(p[0], unit="ms"): p[1] for p in points}, dtype=float)
    return s.dropna()


# ------------------------------------------------------------------ ui pieces
def pill(state):
    col, txt = {"COMPLETED": (C["green"], "Done"), "RUNNING": (C["blue"], "Running"), "PENDING": (C["gray"], "Waiting"),
                "FAILED": (C["red"], "Failed"), "CANCELLED": (C["red"], "Cancelled"), "TIMEOUT": (C["red"], "Timed out"),
                "OUT_OF_MEMORY": (C["red"], "Out of memory")}.get(state or "", ("#c7c7cc", "Not started"))
    return f'<span class="pill" style="background:{col}22;color:{col}"><span class="dot" style="background:{col}"></span>{txt}</span>'


def stepper(rec):
    cells = []
    for key, label in STAGES:
        s = rec["stages"].get(key, {})
        st_ = s.get("state")
        bits = []
        if s.get("cpus") and key in ("an", "fc"):
            bits.append(f'{s["cpus"]} cores')
        if s.get("elapsed") and st_ in ("RUNNING", "COMPLETED", "FAILED", "TIMEOUT"):
            bits.append(s["elapsed"])
        extra = f'<div class="s">{" · ".join(bits)}</div>' if bits else ""
        if st_ == "RUNNING" and s.get("pct") is not None:
            extra += f'<div class="bar"><i style="width:{s["pct"]:.0f}%"></i></div><div class="s">SFINCS {s["pct"]:.0f}%</div>'
        elif st_ == "PENDING":
            if s.get("reason") not in (None, "", "Dependency", "None"):   # only say why when it is not just the previous stage
                extra += f'<div class="s">{s["reason"]}</div>'
        if key == "prep" and s.get("steps"):
            rows = "".join(f'<div class="sr"><span>&#10003; {x["step"]}</span><span>{x["seconds"] // 60}:{x["seconds"] % 60:02d}</span></div>' for x in s["steps"])
            extra += f'<div class="steplist">{rows}</div>'
        cells.append(f'<div class="step"><div class="n">{label}</div><div class="t">{pill(st_)}</div>{extra}</div>')
    return f'<div class="steps">{"".join(cells)}</div>'


def run_line(rec: dict, recs: list, tz: str) -> str:
    """One line on the run of a cycle: when its forecast was ready, how long each stage took, and the time to the
    next forecast (next cycle + the usual delay), instead of the tall stage boxes. Stages still running are named."""
    row = rec.get("row") or {}
    parts = []
    for key, label in STAGES:
        sg = rec["stages"].get(key, {})
        st_ = sg.get("state")
        if st_ == "COMPLETED" and sg.get("elapsed"):
            parts.append(f"{label.lower()} {sg['elapsed'].lstrip('0:') or '0'}")
        elif st_ == "RUNNING":
            parts.append(f"<b>{label.lower()} running</b>" + (f" {sg['pct']:.0f}%" if sg.get("pct") is not None else ""))
        elif st_ in ("FAILED", "TIMEOUT", "CANCELLED", "OUT_OF_MEMORY"):
            parts.append(f'<b style="color:{C["red"]}">{label.lower()} {st_.lower().replace("_", " ")}</b>')
        elif st_ == "PENDING":
            parts.append(f"{label.lower()} waiting")
    tot = ""
    try:
        secs = sum(int(a) * 60 + int(b) for a, b in (x.split(":")[-2:] for x in (rec["stages"][k].get("elapsed") for k, _ in STAGES) if x))
        tot = f" · {secs // 60} min in all" if secs else ""
    except Exception:
        pass
    ready = f"ready {local(row['collected'], tz)}" if row.get("collected") else "not finished yet"
    nxt = ""
    done = []
    for r in recs:
        c = (r.get("row") or {}).get("collected") or ""
        try:
            done.append((pd.Timestamp(r["t0"]), pd.Timestamp(c)))
        except Exception:
            continue
    if done:
        done.sort()
        lag = pd.Series([b - a for a, b in done[-10:]]).median()
        due = done[-1][0] + pd.Timedelta(hours=6) + lag
        now = pd.Timestamp.now("UTC").tz_localize(None)
        m = int((due - now).total_seconds() // 60)
        d_ = due.tz_localize("UTC").tz_convert(tz)
        at = f"{d_.hour % 12 or 12}:{d_.minute:02d} {'am' if d_.hour < 12 else 'pm'} {d_:%Z}"
        nxt = (f" · <b>next forecast in {m // 60} h {m % 60:02d} min</b> (about {at})" if m > 0 else f" · <b>next forecast due now</b> (expected {at})")
    return (f'<div class="card" style="padding:8px 14px;font-size:13px;color:#3c4043">Cycle {pd.Timestamp(rec["t0"]):%H}z, {ready}'
            f'<span style="color:#6e6e73"> · {" · ".join(parts)}{tot}</span>{nxt}</div>')


def card(html):
    st.markdown(f'<div class="card">{html}</div>', unsafe_allow_html=True)


def metric(k, v, s=""):
    return f'<div><div class="k">{k}</div><div class="v">{v}</div><div class="s">{s}</div></div>'


def flood_cards(ser: dict, cfg: dict, t0, issued=None) -> str | None:
    """Seven day cards (local days from the issue time) for the pump station, as in the alert email: each coloured by
    the highest flood level still to come that day, with the hours above that level and the day's highest water.
    Forecast at the pump station with the high-water correction, like the email. None if there is no forecast."""
    pts = (ser.get("forecast") or {}).get("SouthPark_PumpStation") or (ser.get("forecast") or {}).get("USGS_12113415")
    if not pts:
        return None
    tz = cfg.get("tz", "America/Los_Angeles")
    s = ts(pts) + float((ser.get("hwc") or {}).get("USGS_12113415", cfg.get("hwc_m", 0.0)) or 0.0)
    s.index = s.index.tz_localize("UTC").tz_convert(tz).tz_localize(None)
    now = pd.Timestamp(issued if issued is not None else pd.Timestamp.now("UTC")).tz_convert(tz).tz_localize(None)
    now = max(now, pd.Timestamp(t0).tz_localize("UTC").tz_convert(tz).tz_localize(None))
    s = s[s.index >= now]
    if s.empty:
        return None
    lv = [("Minor", cfg["minor_m"], C["minor"])] + ([("Street", cfg["street_ft"] / FT, "#8e24aa")] if cfg.get("street_ft") else []) + [("Major", cfg["major_m"], C["major"])]
    lv.sort(key=lambda x: x[1])
    hm = lambda t: f"{t.hour % 12 or 12}:{t.minute:02d} {'am' if t.hour < 12 else 'pm'}"
    d0 = now.normalize()
    out = []
    for c in range(7):
        d = d0 + pd.Timedelta(days=c)
        w = s[(s.index >= d) & (s.index < d + pd.Timedelta(days=1))]
        hit = [x for x in lv if len(w) and w.max() >= x[1]]
        if hit:
            name, v, col = hit[-1]
            ab = w[w >= v].index
            when = (f"until {hm(ab[-1])}" if ab[0] <= now + pd.Timedelta(minutes=20) else f"{hm(ab[0])}–{hm(ab[-1])}")
            body = (f'<div style="font-weight:700;font-size:13px;margin-top:8px">{name} flood</div>'
                    f'<div style="font-size:12px;margin-top:4px">{when}</div>')
            bg, ink, sub = col, "#fff", "#ffffffcc"
        else:
            body = '<div style="font-size:12.5px;margin-top:14px">No flooding</div>'
            bg, ink, sub = "#f3f4f6", "#1f2328", "#6b7177"
        high = f'<div style="font-size:11.5px;color:{sub};margin-top:8px">high {w.max() * FT:.1f} ft</div>' if len(w) else ""
        out.append(f'<div style="flex:1;min-width:92px;background:{bg};color:{ink};border-radius:10px;padding:10px 6px;text-align:center">'
                   f'<div style="font-weight:700;font-size:14px">{d:%a} {d.day}</div>{body}{high}</div>')
    head = (f'<div style="font-weight:700;font-size:14px;margin:0 0 8px">South Park pump station: next 7 days'
            f'<span style="color:#6e6e73;font-weight:400"> &nbsp;·&nbsp; from {now:%a %b %d}, {hm(now)} {pd.Timestamp(now).tz_localize(tz):%Z}</span></div>')
    return f'<div class="card">{head}<div style="display:flex;gap:8px;flex-wrap:wrap">{"".join(out)}</div></div>'


def local(t, tz):
    return pd.Timestamp(t).tz_localize("UTC").tz_convert(tz).strftime("%a %b %d, %H:%M %Z")


def pick_cycle(label: str, options: list, default: int, state: str):
    """Cycle selectbox whose choice survives the UTC / Pacific switch (its labels change, so Streamlit may treat it
    as a new widget): the chosen value is kept in session state and used as the starting index."""
    cur = st.session_state.get(state)
    v = st.selectbox(label, options, index=options.index(cur) if cur in options else default, format_func=cyc)
    st.session_state[state] = v
    return v


def cyc(t) -> str:
    """Cycle name in the selected time zone, keeping the model cycle hour: 'Sat Nov 28, 16:00 PST (00z)'."""
    T = pd.Timestamp(str(t).replace(" UTC", ""))
    if st.session_state.get("tzmode", "Pacific") == "Pacific":
        return f"{T.tz_localize('UTC').tz_convert(TZ):%a %b %d, %H:%M %Z} ({T:%H}z)"
    return f"{T:%a %b %d, %H:%M} UTC ({T:%H}z)"


def wl_chart(ser, name, title, unit, t0, cfg):
    F = FT if unit == "ft" else 1.0
    corr = ser.get("hwc", {}).get(name, 0.0)
    fig = go.Figure()
    last_obs = None
    # observed solid in the back; nowcast and forecast dotted on top, so the overlap stays visible
    # the pump station has no gauge. Its neighbours: Seattle downstream (low tides drain to the bay level there) and USGS
    # 12113415 4.7 km upstream, above the river-km-11 rock outcrop that holds low tides up near 0 ft
    obs_name, obs_label = (("Seattle_bay", "Downstream gauge: NOAA Elliott Bay, Seattle (9447130)") if name == "SouthPark_PumpStation"
                           else (name, "Observed"))
    if name == "SouthPark_PumpStation":
        up = observed_now(ser, "USGS_12113415", t0)
        if len(up):
            fig.add_trace(go.Scatter(x=up.index, y=up.values * F, name="Upstream gauge: USGS Duwamish at South Park (12113415)",
                                     mode="markers", marker=dict(color="#009E73", size=3.5, opacity=0.75)))
    obs_col = C["obs"]   # observed points black; at the pump station that is the NOAA Elliott Bay gauge, USGS upstream is green
    for key, label, col, w in (("observed", obs_label, obs_col, 0), ("catchup", "Nowcast (observed forcing)", C["an"], 2.0), ("forecast", "Forecast", C["fc"], 2.0)):
        s = observed_now(ser, obs_name, t0) if key == "observed" else ts(ser.get(key, {}).get(name))
        if len(s):
            if key == "observed":
                last_obs = s.index.max()
            if key == "forecast":
                s = s + corr
            if key == "observed":   # points: the model line stays visible through them, peaks are not hidden
                fig.add_trace(go.Scatter(x=s.index, y=s.values * F, name=label, mode="markers", marker=dict(color=col, size=3.5, opacity=0.7)))
            elif key == "catchup" and len(spun_up(s)) < len(s):   # cold start: spin-up faded
                sp = s[s.index <= spun_up(s).index.min()]
                fig.add_trace(go.Scatter(x=sp.index, y=sp.values * F, name="Nowcast spin-up (cold start)", mode="lines",
                                         line=dict(color=col, width=1.2), opacity=0.25, showlegend=False, hoverinfo="skip"))
                s2 = spun_up(s)
                fig.add_trace(go.Scatter(x=s2.index, y=s2.values * F, name=label, mode="lines", line=dict(color=col, width=w)))
            else:
                fig.add_trace(go.Scatter(x=s.index, y=s.values * F, name=label, mode="lines", line=dict(color=col, width=w)))
    # thresholds as shaded bands (AHPS style): each band runs from its level up to the next one, the top one to the chart top.
    # Seattle: the NWS categories from NWPS. South Park and the pump station: the project's minor/major levels and the
    # gate level at which streets flooded in the SPU log. Other gauges have no published thresholds.
    shade = NWS
    bands = []
    cats = (cfg.get("categories") or {}).get(name)
    if cats:
        bands = [(f"NWS {k}", cats[k]) for k in ("action", "minor", "moderate", "major") if k in cats]
    elif name in ("USGS_12113415", "SouthPark_PumpStation"):
        bands = [("minor", cfg["minor_m"]), ("major", cfg["major_m"])] + ([("streets flood (SPU log)", cfg["street_ft"] / FT)] if cfg.get("street_ft") else [])
    if bands:
        bands.sort(key=lambda b: b[1])
        vis = [d[1] for key in ("observed", "catchup", "forecast") for d in ser.get(key, {}).get(name, []) if d[1] is not None]
        top = (max(vis + [bands[-1][1]]) + 0.6) * F
        low = (min(vis) if vis else bands[0][1] - 1) * F
        close = 0.07 * (top - low)          # labels closer than ~7% of the chart height would overlap
        # labels in the right margin, each at its level but pushed up to stay at least `gap` above the one below
        gap, prev = 0.075 * (top - low), -1e9
        fig.update_layout(meta={"bands": [(lab, round(v * F, 3), shade.get(lab.replace("NWS ", ""), "#ff9d00")) for lab, v in bands]})
        for i, (lab, v) in enumerate(bands):
            hi = bands[i + 1][1] * F if i + 1 < len(bands) else top
            col = shade.get(lab.replace("NWS ", ""), "#ff9d00")
            fig.add_hrect(y0=v * F, y1=hi, fillcolor=col, opacity=0.08, line_width=0, layer="below")
            fig.add_hline(y=v * F, line=dict(color=col, width=1), opacity=0.7)
            y = max(v * F, prev + gap); prev = y
            fig.add_annotation(x=1.0, xref="paper", xanchor="left", xshift=6, y=y, yanchor="middle", showarrow=False,
                               text=f"{lab} {v * F:.2f}", font=dict(size=10.5, color=col), align="left")

    fig.add_vline(x=pd.Timestamp(t0), line=dict(color="#8e8e93", dash="dot", width=1))
    if last_obs is not None:   # where the observations currently end
        fig.add_annotation(x=last_obs, y=1.0, yref="paper", text=f"observed to {pd.Timestamp(last_obs).tz_localize('UTC').tz_convert(cfg['tz']):%a %H:%M %Z}",
                           showarrow=False, xanchor="right", yanchor="bottom", font=dict(size=10, color="#6e6e73"))
    # legend under the plot: it wraps on narrow screens and would otherwise run into the title
    fig.update_layout(title=dict(text=title, font=dict(size=15), x=0, xanchor="left", y=0.97, yanchor="top"), height=400,
                      margin=dict(l=60, r=150 if bands else 20, t=60, b=10), paper_bgcolor="white",
                      plot_bgcolor="white", hovermode="x unified", legend=dict(orientation="h", y=-0.24, yanchor="top", x=0, font=dict(size=12)),
                      yaxis=dict(title=dict(text=f"{unit} NAVD88", standoff=6), gridcolor="#f2f2f7", zeroline=False, automargin=True), xaxis=XUTC,
                      font=dict(family=FONT, color="#1d1d1f"))
    return fig


STATION_KEY = {"Seattle_bay": "COOPS_9447130", "SouthPark_PumpStation": "SP_pump_station"}


def station_map(g, domain, name):
    """Small map: the model domain, all gauges faint, this station highlighted."""
    key = STATION_KEY.get(name, name)
    row = g[g.name == key]
    fig = go.Figure()
    if domain:
        lon, lat = zip(*domain)
        fig.add_trace(MAP(lon=lon, lat=lat, mode="lines", line=dict(color="#8e8e93", width=1.5), hoverinfo="skip"))
    sc = g[(g.scored.astype(str).str.lower() == "true") & (g.name != key)]
    fig.add_trace(MAP(lon=sc.lon, lat=sc.lat, mode="markers", marker=dict(size=6, color="#c7c7cc"), text=sc.label, hoverinfo="text"))
    if len(row):
        fig.add_trace(MAP(lon=row.lon, lat=row.lat, mode="markers", marker=dict(size=16, color=C["fc"]), text=row.label, hoverinfo="text"))
        center = dict(lat=float(row.lat.iloc[0]), lon=float(row.lon.iloc[0]))
    else:
        center = dict(lat=47.50, lon=-122.28)
    fig.update_layout(**{MAPKEY: dict(style="carto-positron", center=center, zoom=9.6)}, height=300, margin=dict(l=0, r=0, t=0, b=0), showlegend=False)
    return fig


def gauge_map(g, domain, skill, aoi):
    sk = skill.set_index("gauge") if skill is not None and len(skill) else pd.DataFrame()
    scored = g.scored.astype(str).str.lower() == "true"
    col, txt = [], []
    for r in g.itertuples():
        s = sk.loc[r.name] if r.name in sk.index else None
        v = None if s is None else (s.get("rmse_m") if r.datum == "navd88" else s.get("rmse_anomaly_m"))
        v = None if v is None or pd.isna(v) else float(v)
        col.append(C["gray"] if v is None else C["green"] if v < 0.10 else C["orange"] if v < 0.25 else C["red"])
        txt.append(f"<b>{r.label}</b><br>{str(r.source).upper()} · {'NAVD88' if r.datum == 'navd88' else 'local datum' if r.scored else 'output point'}"
                   + ("" if v is None else f"<br>RMSE {v * err_unit(unit)[1]:.1f} {err_unit(unit)[0]} (nowcast)"))
    fig = go.Figure()
    if domain:
        lon, lat = zip(*domain)
        fig.add_trace(MAP(lon=lon, lat=lat, mode="lines", line=dict(color="#8e8e93", width=1.5), name="Model domain", hoverinfo="skip"))
    fig.add_trace(MAP(lon=g.lon[~scored], lat=g.lat[~scored], mode="markers", marker=dict(size=5, color="#c7c7cc"), name="Output points",
                                   text=[t for t, s in zip(txt, scored) if not s], hoverinfo="text"))
    fig.add_trace(MAP(lon=g.lon[scored], lat=g.lat[scored], mode="markers", marker=dict(size=13, color=[c for c, s in zip(col, scored) if s]),
                                   name="Gauges", text=[t for t, s in zip(txt, scored) if s], hoverinfo="text"))
    if aoi and aoi.get("lat"):
        fig.add_trace(MAP(lon=[aoi["lon"]], lat=[aoi["lat"]], mode="markers", marker=dict(size=18, color=C["orange"]), name="Pump station",
                                       text=[f"<b>{aoi.get('name') or 'Pump station'}</b>"], hoverinfo="text"))
    fig.update_layout(**{MAPKEY: dict(style="carto-positron", center=dict(lat=47.50, lon=-122.28), zoom=10.3)}, height=560, margin=dict(l=0, r=0, t=0, b=0),
                      legend=dict(orientation="h", y=0.01, x=0.01, bgcolor="rgba(255,255,255,.85)"), font=dict(family=FONT))
    return fig


# ------------------------------------------------------------------ page
status = fetch_json("status.json")
VER = (status or {}).get("updated", "")
MANIFEST = fetch_json("manifest.json") or {}
if not status:
    st.title("SPU Flood Forecast System")
    st.warning(f"No snapshot found at {URL or DIR}. The cluster publishes one every 5 minutes; try again shortly.")
    st.stop()
cfg, recs, tz = status["config"], status["cycles"], status["config"]["tz"]
TZ = tz
F = lambda u: FT if u == "ft" else 1.0

def clock_panel(recs: list) -> None:
    """Live clocks (Pacific, Eastern, UTC) and when the next forecast is expected: the next cycle (latest collected
    cycle + 6 h) plus the usual time from cycle to finished forecast (median of the last ten collected cycles).
    Runs in the browser, so it ticks every second without reloading the page."""
    done = []
    for r in recs:
        c = (r.get("row") or {}).get("collected") or ""
        try:
            done.append((pd.Timestamp(r["t0"]), pd.Timestamp(c)))
        except Exception:
            continue
    done.sort()
    if done:
        lag = pd.Series([b - a for a, b in done[-10:]]).median()
        last_t0, last_at = done[-1]
        nxt = last_t0 + pd.Timedelta(hours=6) + lag
        ms = lambda t: int(pd.Timestamp(t).tz_localize("UTC").timestamp() * 1000)
        info = {"last": ms(last_at), "next": ms(nxt)}
    else:
        info = {"last": None, "next": None}
    st.components.v1.html("""
<div id="clk" style="padding-top:18px;font-family:system-ui,-apple-system,'Segoe UI',sans-serif;color:#1f2328;text-align:right;line-height:1.35">
 <div style="display:flex;gap:18px;justify-content:flex-end">
  <div><div id="c_pt" style="font-size:20px;font-weight:600"></div></div>
  <div><div id="c_et" style="font-size:20px;font-weight:600"></div></div>
  <div><div id="c_ut" style="font-size:20px;font-weight:600"></div></div>
 </div>
 <div id="c_nx" style="font-size:12.5px;color:#4f52b2;margin-top:4px"></div>
 <div id="c_ls" style="font-size:11.5px;color:#6b7177"></div>
</div>
<script>
const I=""" + json.dumps(info) + """;
const f=(z,o)=>new Intl.DateTimeFormat('en-US',Object.assign({timeZone:z},o));
const hm=z=>f(z,{hour:'numeric',minute:'2-digit',second:'2-digit',hour12:z!=='UTC',timeZoneName:'short'}).format(new Date());
const dt=(ms)=>f('America/Los_Angeles',{weekday:'short',month:'short',day:'numeric',hour:'numeric',minute:'2-digit',timeZoneName:'short'}).format(new Date(ms));
const tm=(ms)=>f('America/Los_Angeles',{hour:'numeric',minute:'2-digit',timeZoneName:'short'}).format(new Date(ms));
function tick(){
 document.getElementById('c_pt').textContent=hm('America/Los_Angeles');
 document.getElementById('c_et').textContent=hm('America/New_York');
 document.getElementById('c_ut').textContent=hm('UTC');
 if(I.next){const d=I.next-Date.now();
  let t;if(d>0){const h=Math.floor(d/36e5),m=Math.floor(d%36e5/6e4);t='Next forecast in '+(h?h+' h ':'')+m+' min (about '+tm(I.next)+')'}
  else t='Next forecast due now (expected '+tm(I.next)+'); press Refresh now to load it';
  document.getElementById('c_nx').textContent=t;
  document.getElementById('c_ls').textContent='Latest forecast issued '+dt(I.last);}
}
tick();setInterval(tick,1000);
</script>""", height=112)


c_ttl, c_clk = st.columns([3, 2], vertical_alignment="bottom")
with c_ttl:
    st.markdown("# SPU Flood Forecast System")
with c_clk:
    clock_panel(recs)
st.markdown(f'<div class="cycle-sub">South Park, Duwamish River, Seattle · SFINCS compound flood model · data as of {local(status["updated"], tz)}</div>', unsafe_allow_html=True)
# controls in a row under the title (no sidebar)
c_sel, c_ctl = st.columns([3.2, 3.5], vertical_alignment="bottom")
with c_sel:
    _idx = fetch_json("archive/index.json") or {}
    _sets = _idx.get("sets") or {}
    _opts = [f"live/{t}" for t in record_cycles(_sets, [r["t0"] for r in recs])]

    def _cyc_label(o):
        set_, t = o.split("/", 1)
        return cyc(t) + ("  · baseline rerun" if set_ == "baseline" else "")
    _cur = st.session_state.get("cycle_pick")
    sel_full = st.selectbox("Cycle", _opts, index=_opts.index(_cur) if _cur in _opts else 0, format_func=_cyc_label) if _opts else None
    st.session_state["cycle_pick"] = sel_full
    sel_set, sel = sel_full.split("/", 1) if sel_full else ("live", None)
    sel_set = RECORD.get(sel, "live")
with c_ctl:
    # one row that wraps on a phone instead of stacking
    with st.container(horizontal=True, vertical_alignment="center", gap="medium"):
        unit = st.radio("Units", ["ft", "m"], horizontal=True, label_visibility="collapsed")
        st.radio("Time", ["Pacific", "UTC"], horizontal=True, label_visibility="collapsed", key="tzmode",
                 help="Times on charts and tables: Pacific (PST/PDT) or UTC")
        _view = st.session_state.get("main") or "Forecast"   # the tab chosen on the previous run (selector is below)
        auto = st.toggle("Auto-refresh", value=False,
                         key=f"auto_{_view}", help="Reload the data every 60 s (off by default)")
        # re-reads status.json for this viewer only (changed files follow from it); never the global cache
        st.button("Refresh now", on_click=lambda: st.session_state.update(nonce=st.session_state.get("nonce", 0) + 1))
st.caption(f"Cycles at {', '.join(f'{h:02d}z' for h in cfg['hours'])} UTC · thresholds at USGS 12113415: minor {cfg['minor_m'] * F(unit):.2f} {unit}, "
           f"major {cfg['major_m'] * F(unit):.2f} {unit} NAVD88 · snapshot {local(status['updated'], tz)}")
st.caption("A cycle is named by the start time of the NOAA forecasts it is built on (e.g. 18z). Our forecast is prepared about 6 hours later, "
           "once NOAA's ocean forecast is released; the alert emails carry that later issue time in their title.")
MAIN = {"Forecast": None, "Flood map": None, "Performance": ["Our forecast skill", "Compared with other forecasts"],
        "System": ["Runs & logs", "Stations", "About"]}
main = st.segmented_control("View", list(MAIN), key="main", label_visibility="collapsed") or "Forecast"
sub = (st.segmented_control("Section", MAIN[main], key=f"sub_{main}", label_visibility="collapsed") or MAIN[main][0]) if MAIN[main] else None
# which page sections to draw for the chosen tab
views = {"Forecast": {"Forecast"}, "Flood map": {"Report"}}.get(main) or {
    "Our forecast skill": {"Analysis"}, "Compared with other forecasts": {"Compare"},
    "Runs & logs": {"OverviewRuns", "Jobs & logs"}, "Stations": {"Stations"}, "About": {"About"}}[sub]

if views & {"OverviewTiles", "OverviewRuns"}:
    if not recs:
        st.info("No cycles yet.")
    else:
        latest, pk = None, None
        for r_ in [r for r in recs if r.get("has_products")]:    # newest cycle with a daily-peaks table (collect may lag the products)
            pk = fetch_csv(f"cycles/{pd.Timestamp(r_['t0']):%Y%m%dT%H}/peaks.csv")
            if pk is not None and len(pk):
                latest = r_
                break
        u = unit
        if latest:
            top = pk.loc[pk.south_park_m.idxmax()] if pk is not None and len(pk) else None
            tzab = pd.Timestamp(latest["t0"]).tz_localize("UTC").tz_convert(tz).strftime("%Z")   # peaks.csv is in local time
            vals = [("Latest forecast", f"{pd.Timestamp(latest['t0']):%b %d %Hz}", local(latest["t0"], tz)),
                    ("Peak at South Park", "—" if top is None else f"{top.south_park_m * F(u):.2f} {u}", "" if top is None else f"{top.day} {top.time} {tzab}"),
                    ("Flood class", "None" if top is None or not isinstance(top.flood, str) or not top.flood else top.flood.title(),
                     f"minor {cfg['minor_m'] * F(u):.2f}, major {cfg['major_m'] * F(u):.2f} {u}"),
                    ("Cycles", f"{len(recs)}", f"{sum(1 for r in recs if r.get('has_products'))} with products")]
        else:
            vals = [("Latest forecast", "running", "no products yet"), ("Peak at South Park", "—", ""), ("Flood class", "—", ""), ("Cycles", f"{len(recs)}", "")]
        # one wrapping grid: four across on a desktop, two across on a phone
        if "OverviewTiles" in views:
            st.markdown('<div class="tiles">' + "".join(f'<div class="card tile">{metric(k, v, s)}</div>' for k, v, s in vals) + '</div>', unsafe_allow_html=True)
        def cycle_card(r):
            row = r.get("row", {})
            sub = " · ".join(x for x in (f"STOFS {row['stofs_cycle']}" if row.get("stofs_cycle") else "", f"HRRR {row['hrrr_cycle']}" if row.get("hrrr_cycle") else "",
                                          f"GFS {row['gfs_cycle']}" if row.get("gfs_cycle") else "", "backfill" if str(row.get("backfill", "")).lower() == "true" else "",
                                          row.get("warm_from", "")) if x)
            card(f'<div class="cycle-title">{pd.Timestamp(r["t0"]):%a %b %d, %H}z <span class="cycle-sub">· {local(r["t0"], tz)}</span></div>'
                 f'<div class="cycle-sub" style="margin-bottom:10px">{sub or "preparing…"}</div>{stepper(r)}')

        if "OverviewRuns" in views:
            # the newest cycle only, plus any older one still running; the rest folded away
            active = lambda r: any(v.get("state") in ("RUNNING", "PENDING") for v in r["stages"].values())
            show = [recs[0]] + [r for r in recs[1:] if active(r)]
            st.markdown("## Latest cycle")
            for r in show:
                cycle_card(r)
            older = [r for r in recs if r not in show]
            if older:
                with st.expander(f"Earlier cycles ({len(older)})"):
                    for r in older:
                        cycle_card(r)

if "Forecast" in views:
    if sel:
        key = f"{pd.Timestamp(sel):%Y%m%dT%H}"
        r = next((x for x in recs if x["t0"] == sel), None) if sel_set == "live" else None
        if sel_set == "baseline":
            st.caption("Baseline rerun on the GPU (NOAA tide + STOFS surge), prepared with the data available 5.5 h after the cycle time; "
                       "past river forecasts are not archived, so rivers use observed flow held constant.")
        if r is not None:
            ser = fetch_json(f"cycles/{key}/series.json") or {}
        else:   # older cycle: the compact archive copy (forecast, nowcast, forcing); observations come live
            arc = archive_cycle(sel_set, key) or {}
            r = {"t0": sel, "stages": {}, "has_products": False}
            ser = {"forecast": arc.get("forecast", {}), "catchup": arc.get("nowcast", {}), "observed": {}, "forcing": arc.get("forcing", {}),
                   "hwc": {"USGS_12113415": (fetch_json("archive/index.json") or {}).get("hwc_m", cfg.get("hwc_m", 0.0))}}
            src = (arc.get("meta") or {}).get("tide_source", "")
            if sel_set == "live":
                st.caption(f"Archived cycle{' · ' + src if src else ''}. Run details, reports and gauge tables are kept for the newest cycles only.")
        if not ser.get("forecast") and not ser.get("catchup"):
            st.info("No model output yet for this cycle.")
        else:
            # the 7-day flood cards of the alert email: from now for the newest cycle, from the issue (collect) time of an older one
            is_latest = bool(recs) and sel == recs[0]["t0"] and sel_set == "live"
            iss = None if is_latest else pd.Timestamp(((r.get("row") or {}).get("collected") or pd.Timestamp(sel) + pd.Timedelta(hours=6)), tz="UTC")
            fc_html = flood_cards(ser, cfg, sel, iss)
            if fc_html:
                st.markdown(fc_html, unsafe_allow_html=True)
        if r is not None and sel_set == "live" and r.get("stages"):
            st.markdown(run_line(r, recs, tz), unsafe_allow_html=True)
        st.caption("Stations from the ocean upstream: Elliott Bay, the pump station, the South Park gauge, Tukwila, Kent. The map beside each chart shows where it sits. "
                   "Observations are fetched live from NOAA and USGS every 5 minutes, so the observed line keeps extending past the forecast start.")
        g_all, dom = fetch_csv("gauges.csv"), fetch_json("domain.json")
        for name, title in STATIONS:
            if ser.get("forecast", {}).get(name) or ser.get("catchup", {}).get(name):
                cc, cm_ = st.columns([3, 1], vertical_alignment="center")
                with cc:
                    show_fig(wl_chart(ser, name, title, unit, sel, cfg), f"water_level_{name}_{sel}", start=sel)
                with cm_:
                    if g_all is not None:
                        st.plotly_chart(station_map(g_all, dom, name), width="stretch", config=dict(displayModeBar=False, scrollZoom=False))
        met_section(ser, sel)
        if r.get("has_products"):
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("## Daily high water")
                pk = fetch_csv(f"cycles/{key}/peaks.csv")
                if pk is not None:
                    st.dataframe(pk, hide_index=True, width="stretch")
            with c2:
                st.markdown("## Gauge skill (nowcast)")
                sa = fetch_csv(f"cycles/{key}/skill_analysis.csv")
                if sa is None:
                    st.caption("Scored once the products job of this cycle has run.")
                else:
                    cols = [c for c in ("label", "n", "bias_m", "rmse_m", "storm_peak_error_m", "rmse_anomaly_m", "r", "note") if c in sa]
                    st.dataframe(sa[cols].rename(columns={"label": "gauge"}), hide_index=True, width="stretch")
            with st.container(border=True):
                c_t, c_b = st.columns([3, 1], vertical_alignment="center")
                c_t.markdown("**Full forecast report for this cycle:** 2 m flood map around the pump station, forcing, and gauge skill by lead time.")
                c_b.button("Open the report", type="primary", use_container_width=True, key=f"open_report_{key}",
                           on_click=lambda: st.session_state.update(main="Flood map"))

if "Report" in views:
    rec_ = next((r for r in recs if r["t0"] == sel), None) if sel else None
    st.markdown(f"## Flood map · {cyc(sel)}" if sel else "## Flood map")
    st.caption("Forecast maximum flood depth on 2 m terrain around the South Park pump station, over the whole forecast of this cycle. "
               "Use the layer list next to the map to switch basemaps and layers. Pick another cycle in the Cycle list at the top.")
    if not rec_ or not rec_.get("has_products"):
        st.info("No report for this cycle: reports are kept for the newest cycles only, and a new cycle has its report about 30 minutes "
                "after its forecast finishes.")
    else:
        key_ = f"{pd.Timestamp(sel):%Y%m%dT%H}"
        with st.spinner("Loading the report…"):
            html = fetch_report(f"cycles/{key_}/forecast_report.html")
        if html:
            st.download_button("Download the full report (HTML: map, charts, skill tables)", html.encode() if isinstance(html, str) else html,
                               file_name=f"south_park_forecast_{key_}.html", mime="text/html", key=f"dl_report_{key_}")
            page = html if isinstance(html, str) else html.decode("utf-8", errors="ignore")
            # show the flood-map section only: every other section of the report is hidden
            only_map = ("<style>.wrap > section { display: none !important; } .wrap > section:has(#map) { display: block !important; }"
                        ".wrap > header .note { display: none; }</style>")
            st.components.v1.html(page.replace("</head>", only_map + "</head>", 1), height=1150, scrolling=True)
        else:
            st.caption("The report could not be loaded; try again shortly.")

if "Stations" in views:
    g = fetch_csv("gauges.csv")
    if g is not None:
        sa = fetch_csv(f"cycles/{pd.Timestamp(sel):%Y%m%dT%H}/skill_analysis.csv") if sel else None
        st.markdown("## Stations and gauges")
        eu, es = err_unit(unit)
        st.caption(f"Gauges coloured by nowcast RMSE of the selected cycle: green under {0.10 * es:.0f} {eu}, orange {0.10 * es:.0f}–{0.25 * es:.0f} {eu}, "
                   f"red over {0.25 * es:.0f} {eu}, grey not scored yet. "
                   "Small dots are output-only points around the pump station.")
        st.plotly_chart(gauge_map(g, fetch_json("domain.json"), sa, cfg.get("aoi")), width="stretch", config=dict(displaylogo=False))
        st.dataframe(g[g.scored.astype(str).str.lower() == "true"][["name", "label", "source", "datum"]], hide_index=True, width="stretch")

if "Jobs & logs" in views:
    st.markdown("## Ocean boundary corrections")
    bnd = fetch_json("archive/boundary.json") or {}
    pts = {}
    for set_, cyc_ in bnd.items():
        for t0, stns in cyc_.items():
            if RECORD.get(f"{pd.to_datetime(t0, format='%Y%m%dT%H'):%Y-%m-%dT%H}", set_) != set_:
                continue                                       # the same cycle from the set the record shows
            for sid, v in stns.items():
                pts.setdefault(sid, []).append((pd.to_datetime(t0, format="%Y%m%dT%H"), v.get("stofs_correction_m"), v.get("residual")))
    if not pts:
        st.caption("Appears once the publisher has run with the boundary-correction tracking.")
    else:
        eu, es = err_unit(unit)
        fb = go.Figure()
        names = {"EBSW1": "Seattle", "TCNW1": "Tacoma"}
        for sid, col in (("EBSW1", "#0072B2"), ("TCNW1", "#56B4E9")):
            d = pd.DataFrame(sorted(pts.get(sid, [])), columns=["t", "stofs", "ours"]).set_index("t")
            if d.empty:
                continue
            for k, lab, dash, w in (("stofs", "STOFS correction (5-day observed bias)", "solid", 2.2), ("ours", "our start-up correction (24 h)", "dot", 1.6)):
                x = d[k].dropna()
                if len(x):
                    fb.add_trace(go.Scatter(x=x.index, y=x.values * es, name=f"{names.get(sid, sid)}: {lab}", mode="lines+markers",
                                            line=dict(color=col, width=w, dash=dash), marker=dict(size=5),
                                            hovertemplate=f"%{{y:+.1f}} {eu}<extra>{names.get(sid, sid)}: {lab}</extra>"))
        fb.add_hline(y=0, line=dict(color="#8e8e93", width=1))
        fb.update_layout(height=340, margin=dict(l=60, r=20, t=10, b=10), paper_bgcolor="white", plot_bgcolor="white", hovermode="x unified",
                         legend=dict(orientation="h", y=-0.2, x=0, font=dict(size=12)), xaxis=dict(gridcolor="#f2f2f7", title="forecast cycle"),
                         yaxis=dict(title=f"correction added ({eu})", gridcolor="#f2f2f7"), font=dict(family=FONT, color="#1d1d1f"))
        show_fig(fb, "boundary_corrections")
        st.caption("What is added to the ocean boundary at the Seattle and Tacoma tide gauges in each forecast cycle. STOFS correction: "
                   "NOAA's own adjustment, observed minus its last 5 days of nowcast, held over the whole forecast (STOFS corrected "
                   "minus uncorrected files). It absorbs slow ocean signals the model does not simulate, such as El Niño and seasonal "
                   "sea level, but lags them by days. Our start-up correction: observed minus the corrected boundary over the last "
                   "24 h, fading out over the forecast (48 h e-folding). Positive means the forecast was raised.")

    st.markdown("## Slurm queue")
    q = pd.DataFrame(status.get("queue", []))
    if len(q):
        what = {"prep": "download forcing, prepare runs", "an": "nowcast run (observed forcing)", "fc": "7-day forecast run", "pp": "skill, 2 m map, report"}
        q["task"] = q.name.str.extract(r"cyc_(\w+?)_")[0].map(what)
        st.dataframe(q[["job", "name", "task", "state", "elapsed", "node", "cpus", "reason"]], hide_index=True, width="stretch")
    else:
        st.caption("No forecast jobs in the queue.")
    if sel:
        st.markdown(f"## Logs · {pd.Timestamp(sel):%Y-%m-%d %H}z")
        logs = fetch_json(f"cycles/{pd.Timestamp(sel):%Y%m%dT%H}/logs.json") or {}
        groups = [k for k in ("Preparation", "Nowcast SFINCS", "Forecast SFINCS", "Products") if logs.get(k)]
        if groups:
            which = st.radio("Log", groups, horizontal=True, label_visibility="collapsed")
            for fname, text in logs[which].items():
                st.markdown(f"**{fname}**")
                st.code(text or "(empty)", language="text")
        else:
            st.caption("Nothing written yet.")
        if logs.get("run.json"):
            with st.expander("Forecast inputs (run.json)"):
                st.json(logs["run.json"])

# ------------------------------------------------------------------ analysis (skill over one or many cycles)
AN_VARS = {"Water level": "wl", "Wind speed": "wind_ms", "Wind direction": "wind_dir", "Pressure": "pressure_hpa", "Rain": "rain_mmh"}
AN_STATIONS = {"South Park, USGS 12113415": "USGS_12113415", "Seattle, NOAA 9447130": "Seattle_bay",
               "Tukwila Golf Course, USGS 12113390": "USGS_12113390", "Kent, USGS 12113344": "USGS_12113344"}


def pair_metrics(m: pd.Series, o: pd.Series, circular=False) -> dict:
    p = pd.concat({"m": m, "o": o}, axis=1).dropna()
    if len(p) < 6:
        return {"n": len(p)}
    e = p.m - p.o
    if circular:
        e = (e + 180) % 360 - 180
        return {"n": len(p), "mae": float(e.abs().mean()), "bias": float(e.mean()), "rmse": float(np.sqrt((e ** 2).mean()))}
    ss = float(((p.o - p.o.mean()) ** 2).sum())
    return {"n": len(p), "mae": float(e.abs().mean()), "bias": float(e.mean()), "rmse": float(np.sqrt((e ** 2).mean())),
            "r2": float(1 - (e ** 2).sum() / ss) if ss > 0 else np.nan}


def analysis_tab():
    idx = fetch_json("archive/index.json")
    if not idx or not idx.get("sets"):
        st.info("The analysis archive appears once the publisher on Rougarou has been updated.")
        return
    sets = {k: v for k, v in idx["sets"].items() if v}
    sets = {"record": sorted(record_cycles(idx["sets"], []))}   # one record: GPU reforecasts + live GPU cycles
    hwc_m = idx.get("hwc_m", cfg.get("hwc_m", 0.0))
    st.markdown("## Forecast analysis")
    st.caption("Skill of one forecast cycle or a range of cycles against observations: water level at the gauges (NOAA, USGS, fetched live), "
               "wind, pressure and rain at Boeing Field (NWS KBFI). All cycles run on the GPU with the NOAA tide + STOFS surge boundary "
               "(Nov 12–26 reforecast with the data available at the time, then the live cycles). Each cycle is scored on its forecast "
               "from the cycle time up to the latest observation; fix the lead window (e.g. 0–48 h) to compare cycles like for like.")
    set_ = "record"
    c2, c3 = st.columns(2)
    t0s = sorted(f"{pd.Timestamp(t):%Y-%m-%dT%H}" if set_ != "record" else t for t in sets[set_])
    lab = lambda t: f"{pd.Timestamp(t):%Y-%m-%d %H}:00 UTC"
    with c2:
        t_from = pick_cycle("From cycle", t0s, max(0, len(t0s) - 28), "an_from")
    with c3:
        t_to = pick_cycle("To cycle", t0s, len(t0s) - 1, "an_to")
    c4, c5, c6, c7 = st.columns([1.2, 1.6, 1.0, 1.6])
    with c4:
        var_lab = st.selectbox("Variable", list(AN_VARS))
    var = AN_VARS[var_lab]
    with c5:
        stn_lab = st.selectbox("Station", list(AN_STATIONS) if var == "wl" else ["Boeing Field, NWS KBFI"])
    with c6:
        run_ = st.radio("Run", ["Forecast", "Nowcast"], horizontal=True)
    with c7:
        lead = st.slider("Forecast lead (h)", 0, 168, (0, 168), step=6, disabled=run_ == "Nowcast")
    sel = [t for t in t0s if t_from <= t <= t_to]
    if not sel:
        st.warning("The From cycle is after the To cycle.")
        return
    stn = AN_STATIONS.get(stn_lab)
    # observations over the whole range, fetched once
    first, last = pd.Timestamp(sel[0]) - pd.Timedelta("3D"), min(pd.Timestamp.utcnow().tz_localize(None), pd.Timestamp(sel[-1]) + pd.Timedelta("7D"))
    with st.spinner("Fetching observations…"):
        if var == "wl":
            obs = live_obs(stn, str(first.floor("1h")), str(last.floor("5min")))
            obs = obs.resample("15min").mean().dropna() if len(obs) else obs
        else:
            k = kbfi_obs(str(first.floor("1h")), str(last.floor("10min")))
            col = {"rain_mmh": "rain3h_mm"}.get(var, var)
            obs = k[col].dropna() if len(k) and col in k else pd.Series(dtype=float)
            if var == "rain_mmh" and len(obs):
                obs = obs / 3.0                       # 3-h totals -> mean rate
            elif len(obs):
                obs = obs.resample("1h").first() if var == "wind_dir" else obs.resample("1h").mean()
    unit, scale = {"wl": err_unit(unit_), "wind_ms": ("m/s", 1.0), "wind_dir": ("°", 1.0), "pressure_hpa": ("hPa", 1.0), "rain_mmh": ("mm/h", 1.0)}[var]
    rows, pairs, windows = [], [], []
    _keys = [(RECORD.get(t0, "live") if set_ == "record" else set_, f"{pd.Timestamp(t0):%Y%m%dT%H}") for t0 in sel]   # archive files are <YYYYMMDDTHH>.json
    with st.spinner(f"Loading {len(sel)} cycles…"):
        _recs = dict(zip(sel, pmap(lambda k: archive_cycle(*k), _keys)))
    for t0 in sel:
        rec = _recs.get(t0)
        if not rec:
            continue
        key = "forecast" if run_ == "Forecast" else "nowcast"
        if var == "wl":
            m = ts(rec.get(key, {}).get(stn))
            if stn == "USGS_12113415" and key == "forecast":
                m = m + hwc_m
        else:
            m = ts((rec.get("forcing", {}).get(key) or {}).get(var))
        if m.empty:
            continue
        T = pd.Timestamp(t0)
        if key == "forecast":
            m = m[(m.index >= T + pd.Timedelta(hours=lead[0])) & (m.index <= T + pd.Timedelta(hours=lead[1]))]
        else:
            m = spun_up(m[m.index < T]) if var == "wl" else m[m.index < T]
        if var == "rain_mmh":
            m = m.resample("1h").mean().rolling("3h").sum().reindex(obs.index, method="nearest", tolerance=pd.Timedelta("40min")) / 3.0 if len(obs) else m
        o = obs.reindex(m.index, method="nearest", tolerance=pd.Timedelta("10min" if var == "wl" else "40min")) if len(obs) else pd.Series(index=m.index, dtype=float)
        past = m[m.index <= obs.index.max()] if len(obs) else m.iloc[:0]
        met = pair_metrics(m, o, circular=var == "wind_dir")
        cov = met.get("n", 0) / max(1, len(past))
        row = {"cycle": lab(t0), "n": met.get("n", 0), "coverage": cov}
        for k in ("mae", "bias", "rmse", "r2"):
            if k in met:
                row[k] = met[k] * (scale if k != "r2" else 1)
        if var == "wl" and met.get("n", 0):
            e = (m - o).dropna()
            row["within_3in"] = float((e.abs() <= TOL_M).mean())
        rows.append(row)
        pairs.append(pd.DataFrame({"model": m, "obs": o}).dropna().assign(cycle=t0))
        windows.append((t0, m))
    df = pd.DataFrame(rows)
    good = df[(df.n >= 6) & (df.coverage >= 0.5)] if len(df) and "mae" in df else df.iloc[:0]
    if var == "rain_mmh" and good.empty and len(df):
        st.info("Too few rain reports to score: Boeing Field reports rain only as 3-hour totals, and only when it rains. Choose a longer range of cycles.")
        return
    if good.empty:
        st.info("No scored cycles yet in this range: the forecasts have to be in the past to be compared with observations.")
        return
    # aggregated statistics
    st.markdown(f"**{stn_lab} · {var_lab} · {run_.lower()}{'' if run_ == 'Nowcast' else f', lead {lead[0]}–{lead[1]} h'} · {len(good)} of {len(df)} cycles scored**")
    tiles = [("Cycles scored", f"{len(good)} / {len(df)}", "≥50% of the elapsed forecast observed"),
             (f"MAE, mean", f"{good.mae.mean():.1f} {unit}", f"median {good.mae.median():.1f} {unit}"),
             ("Best cycle", f"{good.mae.min():.1f} {unit}", cyc(good.loc[good.mae.idxmin(), "cycle"])),
             ("Worst cycle", f"{good.mae.max():.1f} {unit}", cyc(good.loc[good.mae.idxmax(), "cycle"]))]
    if "r2" in good:
        tiles.append(("R², mean", f"{good.r2.mean():.3f}", f"median {good.r2.median():.3f}"))
    if "within_3in" in good:
        tiles.append(("Within ±3 in", f"{good.within_3in.mean() * 100:.0f}%", f"of all paired values (SPU target {TOL_HIT:.0%})"))
    st.markdown('<div class="tiles">' + "".join(f'<div class="card tile">{metric(k, v, s_)}</div>' for k, v, s_ in tiles[:4]) + '</div>', unsafe_allow_html=True)
    if len(tiles) > 4:
        st.markdown('<div class="tiles">' + "".join(f'<div class="card tile">{metric(k, v, s_)}</div>' for k, v, s_ in tiles[4:]) + '</div>', unsafe_allow_html=True)
    # metrics by cycle
    x = pd.to_datetime(good.cycle.str.replace(" UTC", ""))
    figs = [("mae", f"MAE ({unit})")] + ([("r2", "R²")] if "r2" in good else []) + ([("within_3in", "Within ±3 in (%)")] if "within_3in" in good else []) + ([("bias", f"Bias ({unit})")])
    cols = st.columns(len(figs))
    for c, (k, t) in zip(cols, figs):
        y = good[k] * (100 if k == "within_3in" else 1)
        f = go.Figure(go.Scatter(x=x, y=y, mode="lines+markers", line=dict(color=C["blue"], width=2), marker=dict(size=4)))
        if k == "within_3in":
            f.add_hline(y=TOL_HIT * 100, line=dict(color=C["red"], dash="dot", width=1), annotation_text=f"SPU target {TOL_HIT:.0%}", annotation_position="bottom left")
        f.update_layout(title=dict(text=f"{t} by forecast cycle", font=dict(size=13)), height=260, margin=dict(l=10, r=10, t=40, b=10),
                        paper_bgcolor="white", plot_bgcolor="white", xaxis=dict(gridcolor="#f2f2f7"), yaxis=dict(gridcolor="#f2f2f7"), font=dict(family=FONT))
        with c:
            show_fig(f, f"by_cycle_{k}", table=False)
    # time series: observations and each cycle's forecast over the chosen lead window
    if windows:
        st.markdown("**Time series: observed and each cycle's forecast over the selected lead window**")
        sc_ = (FT if unit_ == "ft" else 1.0) if var == "wl" else 1.0
        ax_unit = ("ft NAVD88" if unit_ == "ft" else "m NAVD88") if var == "wl" else unit
        f = go.Figure()
        t_lo, t_hi = min(w.index.min() for _, w in windows), max(w.index.max() for _, w in windows)
        ob = obs[t_lo:t_hi] if len(obs) else obs
        obs_trace = None
        if len(ob):
            if var == "wl" or var == "wind_dir":
                obs_trace = go.Scatter(x=ob.index, y=ob.values * sc_, name="Observed", mode="markers", marker=dict(color=C["obs"], size=3.5, opacity=0.75))
            elif var == "rain_mmh":
                obs_trace = go.Scatter(x=ob.index - pd.Timedelta("3h"), y=ob.values, name="Observed (3-h mean rate)", mode="lines", line=dict(color=C["obs"], width=2.2, shape="hv"))
            else:
                obs_trace = go.Scatter(x=ob.index, y=ob.values, name="Observed", mode="lines+markers", line=dict(color=C["obs"], width=1.6), marker=dict(color=C["obs"], size=3))
        n = len(windows)
        for i, (t0, w) in enumerate(windows):
            # one hue, light (oldest) to dark (newest): vermillion ramp
            frac = 0.25 + 0.75 * (i / max(1, n - 1))
            col = f"rgba(213, 94, 0, {frac:.2f})"
            f.add_trace(go.Scatter(x=w.index, y=w.values * sc_, name=cyc(t0), mode="markers" if var == "wind_dir" else "lines",
                                   line=dict(color=col, width=1.4), marker=dict(color=col, size=3),
                                   showlegend=False, hovertemplate=f"cycle {cyc(t0)}<br>%{{x|%b %d %H:%M}} UTC: %{{y:.2f}} {ax_unit}<extra></extra>"))
        f.add_trace(go.Scatter(x=[None], y=[None], mode="lines", line=dict(color="rgba(213, 94, 0, 0.9)", width=2),
                               name=f"Forecasts, {n} cycles (darker = newer), lead {lead[0]}–{lead[1]} h" if run_ == "Forecast" else f"Nowcasts, {n} cycles"))
        if obs_trace is not None:   # observations on top of the forecast lines
            f.add_trace(obs_trace)
        if var == "wl" and stn in ("USGS_12113415",):
            for v, labl, col in ((cfg["minor_m"], "minor", NWS["minor"]), (cfg["major_m"], "major", NWS["major"])):
                f.add_hline(y=v * sc_, line=dict(color=col, width=1, dash="dash"), opacity=0.7)
        f.update_layout(height=380, margin=dict(l=10, r=20, t=10, b=10), paper_bgcolor="white", plot_bgcolor="white", hovermode="closest",
                        legend=dict(orientation="h", y=1.08, x=0, font=dict(size=12)), xaxis=XUTC,
                        yaxis=dict(title=ax_unit, gridcolor="#f2f2f7"), font=dict(family=FONT, color="#1d1d1f"))
        show_fig(f, "analysis_timeseries", start=sel[0])
    # scatter of all pairs
    allp = pd.concat(pairs) if pairs else pd.DataFrame(columns=["model", "obs"])
    allp = allp.dropna()
    cA, cB = st.columns([1, 1.3])
    with cA:
        if len(allp):
            sc = 1.0 if var != "wl" else FT if unit_ == "ft" else 1.0
            pm = pair_metrics(allp.model, allp.obs, circular=var == "wind_dir")
            st.markdown(f"**Matched values:** {len(allp):,} · **MAE:** {pm.get('mae', np.nan) * scale:.1f} {unit} · **bias:** {pm.get('bias', np.nan) * scale:+.1f} {unit}"
                        + (f" · **R²:** {pm['r2']:.3f}" if "r2" in pm else ""))
            sample = allp.sample(min(len(allp), 20000), random_state=0)
            ax_unit = ("ft NAVD88" if unit_ == "ft" else "m NAVD88") if var == "wl" else unit
            f = go.Figure(go.Scattergl(x=sample.obs * sc, y=sample.model * sc, mode="markers", marker=dict(size=4, color=C["blue"], opacity=0.45), name="matched values"))
            lo_, hi_ = float(min(sample.obs.min(), sample.model.min()) * sc), float(max(sample.obs.max(), sample.model.max()) * sc)
            f.add_trace(go.Scatter(x=[lo_, hi_], y=[lo_, hi_], mode="lines", line=dict(color="#8e8e93", dash="dash"), name="1:1"))
            f.update_layout(height=430, margin=dict(l=10, r=10, t=10, b=10), paper_bgcolor="white", plot_bgcolor="white",
                            xaxis=dict(title=f"Observed ({ax_unit})", gridcolor="#f2f2f7"), yaxis=dict(title=f"Model ({ax_unit})", gridcolor="#f2f2f7", scaleanchor="x"),
                            legend=dict(orientation="h", y=1.05, x=0), font=dict(family=FONT))
            st.plotly_chart(f, width="stretch", config=dict(displaylogo=False))
    with cB:
        st.markdown("**By forecast cycle**")
        show = good.drop(columns=["coverage"]).copy()
        if "within_3in" in show:
            show["within_3in"] = (show.within_3in * 100).round(0).astype(int).astype(str) + "%"
        ren = {"mae": f"MAE {unit}", "bias": f"bias {unit}", "rmse": f"RMSE {unit}", "r2": "R²", "within_3in": "within ±3 in", "n": "matched values"}
        if "cycle" in show:
            show["cycle"] = show.cycle.map(cyc)
        st.dataframe(show.iloc[::-1].rename(columns=ren).round(3), hide_index=True, width="stretch", height=430)
        step = "15-minute" if var == "wl" else ("3-hour" if var == "rain_mmh" else "hourly")
        st.caption(f"A matched value is one {step} {'forecast' if run_ == 'Forecast' else 'nowcast'} value and the observation at the same time "
                   f"(within {'10 min' if var == 'wl' else '40 min'}), inside the lead window and up to the latest observation. "
                   "All errors are model minus observed.")
        gaps = good[good.coverage < 0.9]
        if len(gaps):
            st.caption("Observations incomplete (under 90% of the elapsed forecast) for: " + ", ".join(cyc(c) for c in gaps.cycle) + ".")



if "Analysis" in views:
    unit_ = unit
    analysis_tab()

# ------------------------------------------------------------------ other providers' forecasts at Seattle
EXT_STYLE = {"petss": ("#009E73", "solid"), "sscofs": ("#CC79A7", "solid"), "ciops": ("#56B4E9", "solid"),
             "stofs2d": ("#E69F00", "dash"), "stofs3d": ("#0072B2", "dash"), "nwm": ("#8B5A2B", "dot")}
LEADS = [(0, 24), (24, 48), (48, 72), (72, 120)]


def ext_cycle(src: str, t0: str):
    return fetch_json(f"external/{src}/{t0}.json")


def _errors(model: pd.Series, obs: pd.Series, t0: pd.Timestamp) -> pd.DataFrame:
    """Model minus observed at the model's 15-min times, with lead [h] from the cycle time."""
    m = model[model.index >= t0]
    o = obs.reindex(m.index, method="nearest", tolerance=pd.Timedelta("8min"))
    e = (m - o).dropna()
    return pd.DataFrame({"err": e.values, "lead": (e.index - t0) / pd.Timedelta("1h")})


def compare_tab():
    idx = fetch_json("external/index.json")
    if not idx or not idx.get("cycles"):
        st.info("Other providers' forecasts appear here once the collector (scripts/external_forecasts.py) runs on Rougarou.")
        return
    meta = idx.get("sources", {})
    ext = {k: sorted(v) for k, v in idx["cycles"].items() if v}
    name = lambda k: meta.get(k, {}).get("label", k)
    sc, ax = (FT, "ft NAVD88") if unit == "ft" else (1.0, "m NAVD88")
    eu, es = err_unit(unit)
    now = pd.Timestamp.utcnow().tz_localize(None)
    st.markdown("## Other forecasts at Seattle")
    st.caption("Public water-level forecasts from other systems at the Seattle tide gauge (NOAA 9447130), against ours and the gauge. "
               "None of them has a point on the Duwamish, so the comparison is at Seattle only. Every series is converted to NAVD88 "
               "(details at the bottom). For each provider the chart shows its latest cycle issued no more than 3 h after our cycle.")
    ours = sorted(RECORD)
    c1, c2 = st.columns([2, 3])
    with c1:
        t_sel = pick_cycle("Our cycle", ours[::-1], 0, "cmp_cycle_v")
    with c2:
        pick = st.multiselect("Providers", list(ext), default=list(ext), format_func=name, key="cmp_src")
    if not t_sel:
        return
    T = pd.Timestamp(t_sel)
    end = T + pd.Timedelta("5D")
    rec = archive_cycle(RECORD[t_sel], f"{T:%Y%m%dT%H}") or {}
    our = ts(rec.get("forecast", {}).get("Seattle_bay"))
    obs = live_obs("Seattle_bay", str((T - pd.Timedelta("1D")).floor("1h")), str(min(now, end).floor("5min")))
    obs = obs.resample("15min").mean().dropna() if len(obs) else obs

    def latest(src):
        c = [t for t in ext.get(src, []) if pd.to_datetime(t, format="%Y%m%dT%H") <= T + pd.Timedelta("3h")]
        return c[-1] if c else None

    def get(src):
        t = latest(src)
        return src, t, (ext_cycle(src, t) if t else None)
    got = {k: (t, r) for k, t, r in pmap(get, pick, 8)}
    f = go.Figure()
    if len(obs):
        f.add_trace(go.Scatter(x=obs.index, y=obs.values * sc, name="Observed", mode="markers",
                               marker=dict(color=C["obs"], size=3.5, opacity=0.75), hovertemplate=f"%{{y:.2f}} {ax}<extra>Observed</extra>"))
    for k in pick:
        t_ext, r = got.get(k, (None, None))
        if not r:
            continue
        col, dash = EXT_STYLE.get(k, ("#8e8e93", "solid"))
        s_ = ts(r.get("series"))
        s_ = s_[s_.index <= end]
        lo, hi = ts(r.get("low")), ts(r.get("high"))
        if len(lo) and len(hi):
            lo, hi = lo[lo.index <= end], hi[hi.index <= end]
            f.add_trace(go.Scatter(x=list(hi.index) + list(lo.index[::-1]), y=list(hi.values * sc) + list(lo.values[::-1] * sc),
                                   fill="toself", fillcolor="rgba(0,158,115,0.12)", line=dict(width=0), hoverinfo="skip",
                                   name=f"{name(k)} 10–90% range"))
        lab_ = f"{name(k)} · {pd.to_datetime(t_ext, format='%Y%m%dT%H'):%b %d %H}z"
        f.add_trace(go.Scatter(x=s_.index, y=s_.values * sc, name=lab_, mode="lines", line=dict(color=col, width=1.6, dash=dash),
                               hovertemplate=f"%{{y:.2f}} {ax}<extra>{lab_}</extra>"))
    if len(our):
        our_ = our[our.index <= end]
        f.add_trace(go.Scatter(x=our_.index, y=our_.values * sc, name=f"SFINCS (ours) · {T:%b %d %H}z", mode="lines",
                               line=dict(color=C["fc"], width=2.6), hovertemplate=f"%{{y:.2f}} {ax}<extra>SFINCS</extra>"))
    f.add_vline(x=T, line=dict(color="#8e8e93", width=1, dash="dot"))
    f.update_layout(height=460, margin=dict(l=10, r=20, t=10, b=10), paper_bgcolor="white", plot_bgcolor="white", hovermode="x unified",
                    legend=dict(orientation="h", y=-0.12, x=0, font=dict(size=12)), xaxis=XUTC,
                    yaxis=dict(title=ax, gridcolor="#f2f2f7"), font=dict(family=FONT, color="#1d1d1f"))
    show_fig(f, f"compare_seattle_{t_sel}", start=T)

    # skill over recent cycles, every provider scored on its own cycles and leads
    st.markdown("**How accurate each forecast has been at Seattle, by how far ahead it was predicting**")
    # cycle range: every system's cycles issued from the From cycle up to 6 h after the To cycle (providers run at other hours)
    t_all = sorted(set(ours) | {f"{pd.to_datetime(t, format='%Y%m%dT%H'):%Y-%m-%dT%H}" for k in pick for t in ext.get(k, [])})
    if not t_all:
        return
    fmt = cyc
    week = [t for t in t_all if pd.Timestamp(t) >= now - pd.Timedelta("7D")] or t_all
    r1, r2 = st.columns(2)
    with r1:
        c_from = pick_cycle("From cycle", t_all, t_all.index(week[0]), "cmp_from_v")
    with r2:
        c_to = pick_cycle("To cycle", t_all[::-1], 0, "cmp_to_v")
    t_from, t_to = pd.Timestamp(c_from), pd.Timestamp(c_to) + pd.Timedelta("6h")
    if t_from >= t_to:
        st.warning("The From cycle is after the To cycle.")
        return
    in_range = lambda t: t_from <= t < t_to
    ob = live_obs("Seattle_bay", str(t_from.floor("1h")), str(min(now, t_to + pd.Timedelta("5D")).floor("5min")))
    ob = ob.resample("15min").mean().dropna() if len(ob) else ob
    if ob.empty:
        st.info("No Seattle observations available right now.")
        return
    jobs = [("ours", t) for t in ours if in_range(pd.Timestamp(t))] + \
           [(k, t) for k in pick for t in ext[k] if in_range(pd.to_datetime(t, format="%Y%m%dT%H"))]

    def load(job):
        k, t = job
        if k == "ours":
            r = archive_cycle(RECORD[t], f"{pd.Timestamp(t):%Y%m%dT%H}") or {}
            return k, pd.Timestamp(t), ts(r.get("forecast", {}).get("Seattle_bay"))
        r = ext_cycle(k, t) or {}
        return k, pd.to_datetime(t, format="%Y%m%dT%H"), ts(r.get("series"))
    with st.spinner(f"Loading {len(jobs)} cycles…"):
        loaded = pmap(load, jobs)
    errs = {}
    for k, t0, m in loaded:
        if len(m):
            errs.setdefault(k, []).append(_errors(m, ob, t0).assign(cycle=t0))
    rows, curve = [], []
    for k, parts in errs.items():
        e = pd.concat(parts)
        if e.empty:
            continue
        lab_ = "SFINCS (ours)" if k == "ours" else name(k)
        row = {"Forecast": lab_, "Cycles": int(e.cycle.nunique())}
        for lo, hi in LEADS:
            x = e[(e.lead >= lo) & (e.lead < hi)].err
            row[f"MAE {lo}–{hi} h ({eu})"] = round(x.abs().mean() * es, 1) if len(x) >= 20 else None
        x = e[e.lead < 48].err
        row[f"Bias 0–48 h ({eu})"] = round(x.mean() * es, 1) if len(x) else None
        row[f"RMSE 0–48 h ({eu})"] = round(float((x ** 2).mean() ** 0.5) * es, 1) if len(x) else None
        row["Within ±3 in, 0–48 h (%)"] = round((x.abs() <= TOL_M).mean() * 100) if len(x) else None
        rows.append(row)
        eb = e.assign(b=(e.lead // 6) * 6).groupby("b")
        g = eb.err
        curve.append((k, lab_, g.apply(lambda v: v.abs().mean() * es), g.apply(lambda v: (v.abs() <= TOL_M).mean() * 100), g.size(),
                      eb.cycle.nunique()))
    if not rows:
        st.info("No cycles with observations in this window yet.")
        return
    hit_view = st.radio("Chart", ["Within ±3 in (%)", f"Mean absolute error ({eu})"], horizontal=True, key="cmp_metric",
                        label_visibility="collapsed") == "Within ±3 in (%)"
    st.caption("**How to read this chart.** Each point pools every forecast issued between the From and To cycles above. For each forecast we "
               "take the water levels it predicted for one 6-hour slice of time after it was issued (0–6 h ahead, 6–12 h ahead, and so on) "
               "and compare each 15-minute value with what the Seattle tide gauge measured. "
               + ("A point at 24–30 h of 45% means that 45% of all the values predicted 24 to 30 hours ahead were within ±3 inches of the "
                  "gauge. Higher is better; the dashed line is SPU's target of 80%. "
                  if hit_view else
                  f"A point at 24–30 h of 4 {eu} means that values predicted 24 to 30 hours ahead were off by 4 {eu} on average. "
                  "Lower is better. ")
               + "It is not an average over the whole forecast. Only times that have already been measured are counted, so the right-hand "
                 "points rest on fewer, older forecasts; hover a point to see how many values and forecasts it uses.")
    f2 = go.Figure()
    for k, lab_, mae, hit, n, nc in curve:
        keep = n >= 10
        y = (hit if hit_view else mae)[keep]
        col, dash = (C["fc"], "solid") if k == "ours" else EXT_STYLE.get(k, ("#8e8e93", "solid"))
        what = "within ±3 in" if hit_view else "average error"
        unit_txt = "%" if hit_view else " " + eu
        f2.add_trace(go.Scatter(x=y.index + 3, y=y.values, name=lab_, mode="lines+markers",
                                customdata=np.column_stack([y.index, y.index + 6, n[keep].values, nc[keep].values]),
                                line=dict(color=col, width=2.6 if k == "ours" else 1.6, dash=dash), marker=dict(size=8 if k == "ours" else 6),
                                hovertemplate=(f"<b>{lab_}</b><br>predicting %{{customdata[0]:.0f}}–%{{customdata[1]:.0f}} h ahead: "
                                               f"%{{y:.{0 if hit_view else 1}f}}{unit_txt} {what}<br>"
                                               "from %{customdata[2]:,.0f} values in %{customdata[3]:.0f} forecasts<extra></extra>")))
    if hit_view:
        f2.add_hline(y=TOL_HIT * 100, line=dict(color="#8e8e93", width=1, dash="dash"), annotation_text=f"SPU target: {TOL_HIT:.0%} within ±3 in",
                     annotation_position="bottom left")
    else:
        f2.add_hline(y=TOL_M * es, line=dict(color="#8e8e93", width=1, dash="dash"), annotation_text="±3 in" + ("" if eu == "in" else " (7.6 cm)"),
                     annotation_position="top left")
    f2.update_layout(height=360, margin=dict(l=70, r=20, t=10, b=10), paper_bgcolor="white", plot_bgcolor="white", hovermode="closest",
                     legend=dict(orientation="h", y=-0.2, x=0, font=dict(size=12)),
                     xaxis=dict(title="how far ahead the forecast was predicting (hours after it was issued, 6-hour steps)", gridcolor="#f2f2f7", range=[0, 120]),
                     yaxis=dict(title=dict(text="% of predicted values within ±3 in" if hit_view else f"average error ({eu})", standoff=8), automargin=True, gridcolor="#f2f2f7",
                                rangemode="tozero", range=[0, 100] if hit_view else None),
                     font=dict(family=FONT, color="#1d1d1f"))
    st.plotly_chart(f2, width="stretch", config=dict(displaylogo=False))
    tab = pd.DataFrame(rows).sort_values(f"MAE 0–24 h ({eu})", na_position="last")
    num = [c for c in tab if c not in ("Forecast", "Cycles")]
    tab[num] = tab[num].apply(pd.to_numeric, errors="coerce")   # numeric for sorting; blanks shown as a dash
    st.dataframe(tab.style.format("{:.1f}", subset=num, na_rep="–").format("{:.0f}", subset=[c for c in num if c.startswith("Within")], na_rep="–"),
                 hide_index=True, width="stretch")
    st.caption(f"Errors are model minus observed, in {eu}, at 15-min steps where the gauge has data, counted from each cycle's own issue time; "
               f"accumulated over the cycles issued from {cyc(t_from)} to 6 h after {cyc(c_to)} (Cycles column: how many per system). Lead windows with fewer than 20 matched values are left blank. "
               "Providers run at different hours, and our first hours start from a nowcast that follows the observed tide, so the "
               "shortest leads are not strictly like for like.")
    with st.expander("Archive coverage: every cycle of every provider is kept for long-term comparison"):
        cov = []
        for k, ts_ in ext.items():
            t = pd.to_datetime(pd.Series(ts_), format="%Y%m%dT%H")
            hrs = meta.get(k, {}).get("hours", [])
            exp = [x for x in pd.date_range(t.min(), t.max(), freq="1h") if x.hour in hrs]
            gaps = sorted(set(exp) - set(t))
            cov.append({"Forecast": name(k), "First cycle": cyc(t.min()), "Latest cycle": cyc(t.max()), "Cycles": len(t),
                        "Missing": len(gaps), "Days": round((t.max() - t.min()) / pd.Timedelta("1D") + 1)})
        st.dataframe(pd.DataFrame(cov), hide_index=True, width="stretch")
        st.caption("Missing = cycles the provider runs that are not in the archive between the first and latest cycle. SSCOFS, STOFS-2D, "
                   "STOFS-3D and NWM gaps of up to a week are refilled automatically from their long-term archives; P-ETSS and CIOPS "
                   "are available for about two days only, so their gaps are permanent.")
    with st.expander("About these forecasts and their datums"):
        for k in ext:
            m_ = meta.get(k, {})
            st.markdown(f"**{name(k)}**: {m_.get('model', '')}. Cycles {', '.join(f'{h:02d}z' for h in m_.get('hours', []))}. "
                        f"Datum: {m_.get('datum', '')}.")
        st.markdown("At 9447130, MLLW is 0.715 m below NAVD88 and MSL is 1.309 m above it (NOAA CO-OPS datums). SSCOFS and CIOPS report "
                    "height above their own model zero, so each cycle carries an offset fitted from the previous 14 days of the model's own "
                    "analysis against the gauge. NOAA's public SSCOFS plots apply an adjustment that is not documented, so values here can "
                    "differ from tidesandcurrents.noaa.gov.")


if "Compare" in views:
    compare_tab()

if "About" in views:
    st.markdown("## What this is")
    st.markdown("A compound-flood forecast for South Park on the Duwamish River in Seattle, run for Seattle Public Utilities by The Water Institute. "
                "The model is SFINCS, a fast hydrodynamic model of the lower Duwamish and Green River from Elliott Bay to Auburn, on cells of 12.5 to 50 m "
                "with 2 m terrain detail inside each cell. It is driven by the ocean, the rivers and the weather, and it predicts water levels along the river "
                "and over the land for the next 7 days. Water levels are in feet or metres above NAVD88.")
    c1, c2 = st.columns(2)
    with c1:
        card('<div class="k" style="color:#2b6f7c;font-weight:600">NOWCAST</div><div style="margin-top:6px">The model run <b>up to now</b> with what was actually observed: '
             'NOAA tide gauges at Seattle and Tacoma for the ocean, gauged river flows, and the hourly HRRR weather analyses. It brings the model state up to the cycle time and shows how '
             'well the model reproduces the last days (its skill under perfect forcing). In the charts it is the <span style="color:#5ac8fa;font-weight:600">teal</span> line, ending at the cycle time.</div>')
    with c2:
        card('<div class="k" style="color:#c85a17;font-weight:600">FORECAST</div><div style="margin-top:6px">The model run <b>7 days ahead</b> from the end state of the nowcast, driven by forecasts: '
             'NOAA STOFS ocean levels (tide plus surge, corrected against the gauges), the Northwest River Forecast Center flow for the Green River, rain-based estimates for the Black River, '
             'and HRRR (first 48 h) then GFS weather: wind, pressure and rain. In the charts it is the <span style="color:#ff9f0a;font-weight:600">orange</span> line, starting at the cycle time. '
             f'The South Park forecast includes a {cfg.get("hwc_m", 0.0) * err_unit(unit)[1]:+.{2 if unit == "ft" else 1}f} {err_unit(unit)[0]} high-water correction from the model calibration.</div>')
    st.markdown("## A forecast cycle")
    st.markdown("Cycles are named after the NOAA model cycle time they use, 00z and 12z (UTC). NOAA posts the ocean forecast about 5 to 6 hours after that time, so the "
                "cycle then runs in four stages, shown under System › Runs & logs: **Preprocessing** (download all inputs, build the two runs), **Nowcast** (10 min, or up to an hour after a cold start), "
                "**Forecast** (3 to 4 hours), **Products** (gauge skill, 2 m flood map, report). Each cycle's nowcast continues from the previous one, so the model state carries forward "
                "from cycle to cycle. Products for the 00z cycle are ready around 10 to 11 UTC (2 to 3 am Pacific); for 12z around 10 to 11 pm UTC.")
    st.markdown("## Reading the charts")
    st.markdown("Black is observed. Where an older cycle's orange line overlaps the black line, the gap is forecast error at that lead time; the gap between teal and black is the model's own error. "
                "Dashed lines at South Park are the minor and major flood levels at USGS gauge 12113415 and, in purple, the gate level at which streets flooded in the SPU pump-station log"
                + (f" ({cfg['street_ft']:.1f} ft). " if cfg.get("street_ft") else ". ") +
                "The 2 m flood map in each cycle's report shows where the forecast maximum water level stands above the ground around the pump station: blue from the river and bay, green where rain ponds higher than the river could reach.")
    st.markdown("## Where the numbers come from")
    st.markdown("Ocean: NOAA STOFS-2D-Global and CO-OPS gauges 9447130 (Seattle), 9446484 (Tacoma). Rivers: NWS/NWRFC forecast point AUBW1 (Green River near Auburn), USGS 12113344 (Kent), "
                "12113346 (Springbrook Creek), King County gauges 03G, 03u, 03V. Weather: NOAA HRRR and GFS. Skill: 26 USGS, NOAA and King County gauges inside the model domain (System › Stations). "
                "The system runs on The Water Institute's Rougarou cluster; this page reads a snapshot it publishes every 5 minutes, so it is 5 to 10 minutes behind.")
    st.caption("Experimental guidance, not an official flood warning. For warnings see the National Weather Service Seattle office.")

@st.fragment(run_every=60)
def _auto_refresh():
    """Every 60 s: re-read status.json (its key changes each minute) and rerun the page when a new snapshot is out,
    or every 5 min for the live observations. Only this viewer's page reruns; the shared cache is left alone."""
    now = time.time()
    st.session_state.setdefault("last_full", now)
    new = (fetch_json("status.json") or {}).get("updated", VER)
    if new != VER or now - st.session_state["last_full"] >= 300:
        st.session_state["last_full"] = now
        st.rerun(scope="app")


if auto:
    st.session_state["last_full"] = time.time()
    _auto_refresh()
