import json
import os
import time
import urllib.request
from io import BytesIO

import folium
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy.spatial import cKDTree
from streamlit_folium import st_folium


class _Timer:
    """Prints elapsed time for a block to the terminal (not the browser) —
    run `streamlit run app.py` from a terminal and watch its output while
    you interact with the app to see which stage is actually slow."""
    def __init__(self, label):
        self.label = label
    def __enter__(self):
        self.t0 = time.perf_counter()
        return self
    def __exit__(self, *exc):
        print(f"[TIMER] {self.label}: {time.perf_counter() - self.t0:.3f}s")

# =============================================================================
# Page configuration
# =============================================================================
st.set_page_config(page_title="Coastwide AEP Comparison Dashboard", layout="wide")

# Bump DATA_VERSION whenever an asset changes: everything is cached by URL,
# so a new query string forces a fresh download (and skips GitHub's CDN copy).
# LWI_ASSET_BASE (env var) points the app at a local copy of assets/ for testing.
DATA_VERSION = "2026-12-12-fullmesh"
ASSET_BASE = os.environ.get(
    "LWI_ASSET_BASE",
    "https://raw.githubusercontent.com/akhalid-twi/dashboards/main/lwi-aep-comparison-dashboard/assets/")
FULL_BASE = f"{ASSET_BASE}fullmesh/"
INDEX_URL = f"{FULL_BASE}index.parquet?v={DATA_VERSION}"
FULLMESH_JSON_URL = f"{FULL_BASE}fullmesh.json?v={DATA_VERSION}"
OVERLAYS_URL = f"{ASSET_BASE}overlays.json?v={DATA_VERSION}"
# PNG overlays are fetched by the BROWSER (and cached there), never by Python.
WSE100_PNG_URL = f"{FULL_BASE}combined_100yr_wse.png?v={DATA_VERSION}"
# 100-yr flood depth as web-map tiles, from the deliverable AEP raster
# (Compound Combined TC and NTC, No Bias Correction, 50-ft cells)
DEPTH_TILES_URL = f"{FULL_BASE}depth100/{{z}}/{{x}}/{{y}}.png?v={DATA_VERSION}"
DEPTH_JSON_URL = f"{FULL_BASE}depth100/tiles.json?v={DATA_VERSION}"
FEMA_PNG_URL = f"{ASSET_BASE}fema_zones.png?v={DATA_VERSION}"
WET100_PNG_URL = f"{ASSET_BASE}combined_100yr_wet.png?v={DATA_VERSION}"
MAX_SNAP_M = 1500           # clicks farther than this from any cell are ignored

DEFAULT_MAP_CENTER = [29.95, -89.90]

# The map's height matches the plot column (cell header line + chart), so
# the two panels line up top and bottom for screenshots.
# Chart text sizes (px) — large so they stay legible when a screenshot of
# the dashboard is shrunk to fit a one-page PDF. Legend a bit smaller so
# all four scenarios fit in the stacked legend above the plot.
TICK_PX, LEGEND_PX, AXIS_TITLE_PX, ANNOTATION_PX = 32, 26, 38, 30
N_LEGEND_LINES = 5          # "Scenario" title + 4 curves
LEGEND_TOP_PX = int(25 + 1.4 * LEGEND_PX * N_LEGEND_LINES)  # top margin holding the legend
PLOT_AREA_PX = 415          # height of the plotting area itself (unchanged)
CHART_HEIGHT = PLOT_AREA_PX + LEGEND_TOP_PX + 10
CELL_HEADER_PX = 34         # "Cell: ... | FEMA BFE" line + Streamlit's element gap
MAP_HEIGHT = CHART_HEIGHT + CELL_HEADER_PX
COLOUR_BAR_PX = 46        # colour bar line above the map (part of MAP_HEIGHT)
TEXT_COLOR = "#1A1A1A"     # near-black chart text, legible in screenshots
DEFAULT_MAP_ZOOM = 10

# -----------------------------------------------------------------------
# Session state
# -----------------------------------------------------------------------
if "map_center" not in st.session_state:
    st.session_state.map_center = DEFAULT_MAP_CENTER
if "map_zoom" not in st.session_state:
    st.session_state.map_zoom = DEFAULT_MAP_ZOOM

# -----------------------------------------------------------------------
# Data (all cached by URL)
#   index.parquet : every model cell with a curve -> cell_id, lat, lon, block
#   blocks/bNNN   : the curves of 8,192 neighbouring cells, int16 hundredths
#                   of a foot; only the block of the clicked cell is fetched.
# -----------------------------------------------------------------------
def _fetch(url):
    if url.startswith(("http://", "https://")):
        with urllib.request.urlopen(url) as response:
            return response.read()
    with open(url.split("?")[0], "rb") as f:
        return f.read()


@st.cache_data
def load_json(url):
    return json.loads(_fetch(url))


@st.cache_resource
def load_index(url):
    """Cell table + a KD-tree on unit-sphere xyz (chord ~ distance)."""
    idx = pd.read_parquet(BytesIO(_fetch(url)))
    la, lo = np.radians(idx["lat"].to_numpy(float)), np.radians(idx["lon"].to_numpy(float))
    xyz = np.column_stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])
    return idx, cKDTree(xyz)


@st.cache_data(max_entries=64)
def load_block(block):
    """Curves of one block as WSE in ft. Stored as steps: per scenario, in
    return-period order, each value minus the last non-missing one before it
    (hundredths of a foot), so the running sum over non-missing entries
    gives the curve back."""
    df = pd.read_parquet(BytesIO(_fetch(f"{FULL_BASE}blocks/b{block:03d}.parquet?v={DATA_VERSION}")))
    df = df.set_index("cell_id")
    cc = [c for c in df.columns if "|" in c]
    for key in sorted({c.split("|")[0] for c in cc}):
        cols = sorted([c for c in cc if c.startswith(key + "|")], key=lambda c: float(c.split("|")[1]))
        step = df[cols].to_numpy("float64", na_value=np.nan)
        ok = np.isfinite(step)
        run = np.cumsum(np.where(ok, step, 0.0), axis=1)
        df[cols] = np.where(ok, run / 100.0, np.nan)
    return df


def nearest_cell(lat, lon):
    la, lo = np.radians(lat), np.radians(lon)
    d, i = TREE.query([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])
    return int(i), float(d) * 6371000.0


with _Timer("load index"):
    INDEX, TREE = load_index(INDEX_URL)
    FULL = load_json(FULLMESH_JSON_URL)
    OVERLAYS = load_json(OVERLAYS_URL)
    DEPTH = load_json(DEPTH_JSON_URL)
N_MESH_CELLS = FULL["n_cells_mesh"]
N_CELLS = len(INDEX)

if "selected_idx" not in st.session_state:
    st.session_state.selected_idx = nearest_cell(*DEFAULT_MAP_CENTER)[0]


# -----------------------------------------------------------------------
# Header
# -----------------------------------------------------------------------
st.title("Coastwide — AEP Comparison Dashboard")

# -----------------------------------------------------------------------
# Disclaimer + About — a full gating dialog shown automatically on first
# load / a real page refresh (session_state resets then). Must be
# explicitly dismissed via the button; closing it does trigger one rerun,
# which is expected/appropriate here since this is an intentional gate,
# not a passing hint.
# -----------------------------------------------------------------------
if "seen_disclaimer_dialog" not in st.session_state:
    st.session_state.seen_disclaimer_dialog = False


@st.dialog("Disclaimer & About This Dashboard")
def show_disclaimer_dialog():
    st.markdown(
        """
**DRAFT — NOT FOR REDISTRIBUTION. Not to be used for decision making.** © The Water Institute

---

Compares AEP (Annual Exceedance Probability) curves — Water Surface Elevation vs. return
period — at any HEC-RAS model cell, alongside FEMA's regulatory flood elevations.

**TC** = Tropical Cyclone; **Non-TC** = non-tropical events.

- **TC Surge AEP (CPRA)** — surge + discharge + wind + no rainfall (645 CPRA ADCIRC storms rerun
  in HEC-RAS).
- **TC Compound AEP** — surge + discharge + wind + rainfall runoff (10,000 runs, optimally sampled,
  ran on HEC-RAS).
- **Non-TC Compound AEP** — surge + discharge + wind + rainfall runoff from synthetic non-tropical
  events, run on HEC-RAS per subregion; each point uses its own subregion.
- **Combined Compound AEP** — TC Compound and Non-TC Compound combined as independent sources into one
  annual exceedance curve.

**Map** — the colours are the Combined Compound 100-yr flood depth (AEP raster deliverable, no bias
correction). Click anywhere: the click selects the nearest of the model's HEC-RAS cells (all of
them, not a sample) and plots its curves, with its 100-yr FEMA BFE as a reference line where one
exists.

**Map layers** (layer control, top-right): FEMA A/V flood zones and the Combined Compound 100-yr
wetted area, both off by default.
        """
    )
    if st.button("I understand, continue"):
        st.rerun()


# Mark it seen as soon as it is shown, so closing it with X (or clicking
# outside it) does not reopen it on every map click / rerun.
if not st.session_state.seen_disclaimer_dialog:
    st.session_state.seen_disclaimer_dialog = True
    show_disclaimer_dialog()

# Popover stays available afterward for re-reading the dashboard info
# (not the disclaimer gate itself) without needing a full page refresh.
with st.popover("ℹ️ About this dashboard"):
    st.markdown(
        """
Compares AEP (Annual Exceedance Probability) curves — Water Surface Elevation vs. return
period — at any HEC-RAS model cell, alongside FEMA's regulatory flood elevations.

**TC** = Tropical Cyclone; **Non-TC** = non-tropical events.

- **TC Surge AEP (CPRA)** — the 645 CPRA ADCIRC storms, rerun through HEC-RAS. Coastal boundary/wind
  forcing from ADCIRC; river discharge from USGS gages, randomly sampled during hurricane season.
  Surge only — no varying rainfall or soil moisture.

- **TC Compound AEP** — also HEC-RAS, but adds rainfall-driven runoff on top of that same 645-storm
  basis. 645 storms x 500 rainfall realizations x 5 soil moisture conditions = 1,612,500 scenarios,
  optimally sampled down to 10,000 runs.

- **Non-TC Compound AEP** — synthetic non-tropical events with the same forcings as TC Compound
  (surge / coastal stage, river discharge, wind and rainfall runoff), run on HEC-RAS separately for
  each of the four subregions (West, Central, Southeast, Northeast). Each point shows the curve of
  the subregion it lies in.

- **Combined Compound AEP** — TC Compound and Non-TC Compound treated as independent sources: the annual chance of
  exceeding a water level is 1 − (1 − P<sub>TC</sub>) × (1 − P<sub>Non-TC</sub>). It is never below
  either curve and mostly follows TC at the longer return periods.

**Cells** — every cell of the HEC-RAS mesh that has at least one curve can be selected: click
anywhere on the map, wet or dry, and the nearest cell centre is picked. The background is the
Combined Compound 100-yr **flood depth** (ft) from the AEP raster deliverable (Compound Combined TC
and NTC, no bias correction, 50-ft cells), shown at up to ~38 m detail; uncoloured areas are dry at
the 100-yr level. Depth includes permanent water (Gulf, lakes, channels). A curve is missing where
that scenario never wets the cell. Only the curves of the cells near the click are downloaded.

**Map layers** (layer control, top-right, off by default, loaded only when switched on):
- **FEMA flood zones** — A (blue) and V (purple) zone extents, with the BFE range in the layer name.
  The plot header shows the 100-yr BFE at the selected point.
- **Combined Compound 100-yr wetted area** — full mesh, cells with at least half their area under
  the Combined Compound 100-yr water level (includes permanent water).
- **Combined Compound 100-yr WSE by model cell** — one colour per HEC-RAS cell (the value the plot
  uses at 100-yr), for comparison with the depth raster.

*Draft, work-in-progress — see disclaimer at the bottom of the page.*
        """,
        unsafe_allow_html=True,
    )

# -----------------------------------------------------------------------
# Always-visible, compact summary under the title — a quick reminder of
# what the curves mean without needing to reopen the popover. Shorter
# than the full popover text; see the popover above for the fuller version.
# -----------------------------------------------------------------------
st.markdown(
    """
**TC** = Tropical Cyclone; **Non-TC** = non-tropical events. Click anywhere on the coloured map to compare:
- **TC Surge AEP (CPRA)** — surge + discharge + wind + no rainfall (645 CPRA ADCIRC storms rerun in HEC-RAS)
- **TC Compound AEP** — surge + discharge + wind + rainfall runoff (10,000 runs, optimally sampled, ran on HEC-RAS)
- **Non-TC Compound AEP** — surge + discharge + wind + rainfall runoff from synthetic non-tropical events, run on HEC-RAS per subregion
- **Combined Compound AEP** — TC Compound and Non-TC Compound combined as independent sources (dashed)

**Map** — colours = Combined Compound 100-yr flood depth (AEP raster); a click selects the nearest model cell (any of them, not a sample). FEMA zones and the Combined 100-yr wetted area are in the layer control (top-right).
"""
)

col_map, col_plot = st.columns([3, 2])

# Thin black frame around the map panel and around the plot panel, so a
# screenshot of the two reads as a framed figure. Streamlit adds a
# st-key-<key> class to keyed containers; st.html with only a <style>
# block takes no space on the page.
st.html("""
<style>
.st-key-map_frame, .st-key-plot_frame {
    border: 1px solid #000;
    border-radius: 0;
    padding: 6px;
}
</style>
""")

# -----------------------------------------------------------------------
# Handle a click from the PREVIOUS run before building the map, so the
# selected marker reflects the latest click on this render.
# -----------------------------------------------------------------------
def select_click(click):
    """Select the model cell nearest to a map click. The map keeps the zoom
    the user chose (only zooms in to 13 if they were further out)."""
    i, dist_m = nearest_cell(click["lat"], click["lng"])
    if dist_m < MAX_SNAP_M and st.session_state.selected_idx != i:
        st.session_state.selected_idx = i
        st.session_state.map_center = [float(INDEX.lat.iat[i]), float(INDEX.lon.iat[i])]
        st.session_state.map_zoom = max(st.session_state.map_zoom, 13)


if "aep_interactive_map" in st.session_state and st.session_state["aep_interactive_map"]:
    last_click = st.session_state["aep_interactive_map"].get("last_clicked")
    if last_click:
        select_click(last_click)

# -----------------------------------------------------------------------
# Map (left column)
#
# IMPORTANT: the map is built FRESH every rerun, NOT cached. st_folium
# implements feature_group_to_add by calling .add_to(m) on the passed-in
# map object, i.e. it MUTATES it. Earlier this map was wrapped in
# @st.cache_resource to avoid rebuilding it on every click — but since
# cache_resource returns the exact same singleton object every time (and
# is shared server-wide, not per-session), every click permanently welded
# another copy of the selection marker onto that one shared map, which is
# what caused the map to break/disappear after a point was selected.
#
# The actual expensive part was never the Python-side construction here
# (that was always well under 1s even with markers/FEMA polygons included)
# — it was st_folium's browser-side rendering, which is already reduced by
# capping the point count and simplifying/dissolving the FEMA polygons at
# export time. So rebuilding fresh each run is both correct AND fast.
# -----------------------------------------------------------------------
def colour_bar_html(leg):
    """Colour bar for the depth background, drawn ABOVE the map (not on it)."""
    lo, hi = leg["lo"], leg["hi"]
    stops = ", ".join(f"{c} {100 * (v - lo) / (hi - lo):.1f}%" for c, v in zip(leg["colors"], leg["stops"]))
    ticks = "".join(
        f'<span style="position:absolute;left:{100 * (v - lo) / (hi - lo):.1f}%;transform:translateX(-50%)">{v:g}</span>'
        for v in leg["stops"])
    sw = lambda c, a: f'<span style="display:inline-block;width:14px;height:12px;background:{c};opacity:{a};border:1px solid #888;vertical-align:middle"></span>'
    return f"""
<div style="font-family:'Source Sans Pro',sans-serif;font-size:14px;color:#1A1A1A;display:flex;align-items:center;gap:14px;height:{COLOUR_BAR_PX - 8}px">
  <div style="white-space:nowrap"><b>Combined Compound 100-yr flood depth</b> (ft)</div>
  <div style="flex:1;min-width:180px;position:relative;padding-bottom:16px">
    <div style="height:12px;border:1px solid #888;background:linear-gradient(to right, {stops})"></div>
    <div style="position:absolute;left:0;right:0;top:14px;font-size:12px">{ticks}</div>
  </div>
  <div style="white-space:nowrap;font-size:13px">≥ {hi:g} ft darkest; uncoloured = dry</div>
</div>"""


with col_map, st.container(key="map_frame"):
    st.html(colour_bar_html(DEPTH["legend"]))
    with _Timer("build map"):
        m = folium.Map(location=DEFAULT_MAP_CENTER, zoom_start=DEFAULT_MAP_ZOOM, tiles="OpenStreetMap",
                       )

        folium.TileLayer(
            tiles=DEPTH_TILES_URL, attr="LWI AEP rasters (The Water Institute)",
            name="Combined Compound 100-yr flood depth (AEP raster)", overlay=True, control=True, show=True,
            min_zoom=0, max_zoom=19, max_native_zoom=DEPTH["max_native_zoom"],
            min_native_zoom=DEPTH["min_zoom"], bounds=FULL["bounds"],
        ).add_to(m)
        folium.raster_layers.ImageOverlay(
            image=WSE100_PNG_URL, bounds=FULL["bounds"], interactive=False, show=False,
            name="Combined Compound 100-yr WSE by model cell (grey = less than half wet)",
        ).add_to(m)
        b = OVERLAYS["bounds"]
        fema_rng = OVERLAYS.get("fema_bfe_range", {})
        rng = ", ".join(f"{z}: {lo:.0f}–{hi:.0f} ft" for z, (lo, hi) in sorted(fema_rng.items()))
        folium.raster_layers.ImageOverlay(
            image=FEMA_PNG_URL, bounds=b, interactive=False, show=False,
            name=f"FEMA flood zones (blue A, purple V; BFE {rng})",
        ).add_to(m)
        w = OVERLAYS["combined_100yr_wet"]
        folium.raster_layers.ImageOverlay(
            image=WET100_PNG_URL, bounds=b, interactive=False, show=False,
            name=f"Combined Compound 100-yr wetted area (≥{w['wet_frac']:.0%} of cell wet)",
        ).add_to(m)
        folium.LayerControl().add_to(m)

        # Right-click anywhere on the map to get its coordinates, similar
        # to Google Maps' "What's here?" — opens a popup with lat/lon and
        # a one-click copy button. Leaflet doesn't have this built in, so
        # it's added via a small injected JS handler on the map's own
        # contextmenu (right-click) event.
        #
        # Wrapped in a retry loop rather than binding immediately: st_folium
        # doesn't render the same way a plain folium.Map().save() does, so
        # a script that assumes the map variable already exists can run
        # before Leaflet has actually finished initializing it — the
        # handler then silently never binds (a console error, invisible
        # unless dev tools are open), and the browser's native right-click
        # menu shows instead since preventDefault() never gets called.
        map_var = m.get_name()
        rightclick_js = f"""
        (function() {{
            var attempts = 0;
            var tryBind = function() {{
                attempts++;
                if (typeof {map_var} !== 'undefined' && {map_var}) {{
                    {map_var}.on('contextmenu', function(e) {{
                        e.originalEvent.preventDefault();
                        var lat = e.latlng.lat.toFixed(6);
                        var lng = e.latlng.lng.toFixed(6);
                        var content = '<b>Lat:</b> ' + lat + '<br><b>Lng:</b> ' + lng +
                            '<br><button onclick="navigator.clipboard.writeText(\\'' + lat + ', ' + lng + '\\')">'
                            + 'Copy coordinates</button>';
                        L.popup()
                            .setLatLng(e.latlng)
                            .setContent(content)
                            .openOn({map_var});
                    }});
                    console.log('[right-click coords] bound successfully after ' + attempts + ' attempt(s)');
                }} else if (attempts < 20) {{
                    setTimeout(tryBind, 250);
                }} else {{
                    console.warn('[right-click coords] gave up waiting for map variable {map_var}');
                }}
            }};
            tryBind();
        }})();
        """
        m.get_root().script.add_child(folium.Element(rightclick_js))

        fg_selected = folium.FeatureGroup(name="Selected Cell Marker")
        sel = INDEX.iloc[st.session_state.selected_idx]
        for radius, weight, fill in [(9, 3, 0.0), (3, 1, 1.0)]:     # ring + dot
            folium.CircleMarker(
                location=[float(sel["lat"]), float(sel["lon"])], radius=radius,
                color="#D50000", weight=weight, fill=fill > 0, fill_color="#D50000", fill_opacity=fill,
                tooltip=f"Cell {int(sel['cell_id'])}",
            ).add_to(fg_selected)

    with _Timer("st_folium render (browser round-trip)"):
        map_data = st_folium(
            m,
            center=st.session_state.map_center,
            zoom=st.session_state.map_zoom,
            feature_group_to_add=fg_selected,
            width='stretch',
            height=MAP_HEIGHT - COLOUR_BAR_PX,
            returned_objects=["last_clicked"],
            key="aep_interactive_map",
        )

# -----------------------------------------------------------------------
# Handle a click from THIS run
# -----------------------------------------------------------------------
if map_data and map_data.get("last_clicked"):
    select_click(map_data["last_clicked"])

# -----------------------------------------------------------------------
# AEP comparison plot (right column)
# -----------------------------------------------------------------------
sel = INDEX.iloc[st.session_state.selected_idx]
with _Timer("load block"):
    blk = load_block(int(sel["block"]))
selected_row = blk.loc[int(sel["cell_id"])].copy()
selected_row["cell_id"] = int(sel["cell_id"])
CURVES = {}
for c in blk.columns:
    if "|" in c:
        key, rp = c.split("|")
        CURVES.setdefault(key, []).append((float(rp), c))
aep_data = {key: {rp: (None if pd.isna(selected_row[c]) else float(selected_row[c])) for rp, c in sorted(CURVES[key])}
            for key in ["CPRA_Base", "LWI_TC_Base", "LWI_NTC_Base", "LWI_Combined_Base"] if key in CURVES}

COLOR_MAP = {
    "CPRA_Base": dict(color="#1E88E5", dash="solid", width=3),
    "LWI_TC_Base": dict(color="#F57C00", dash="solid", width=3),
    "LWI_NTC_Base": dict(color="#2E7D32", dash="solid", width=3),
    "LWI_Combined_Base": dict(color="#6A1B9A", dash="dash", width=3),
}

LABEL_MAP = {
    "CPRA_Base": "TC Surge AEP (CPRA)",
    "LWI_TC_Base": "TC Compound AEP",
    "LWI_NTC_Base": "Non-TC Compound AEP",
    "LWI_Combined_Base": "Combined Compound AEP",
}

with col_plot, st.container(key="plot_frame"):
    _t0_plot = time.perf_counter()
    raw_bfe = selected_row.get("fema_bfe")
    try:
        fema_bfe = float(raw_bfe) if raw_bfe is not None and not pd.isna(raw_bfe) else None
    except (ValueError, TypeError):
        fema_bfe = None
    bfe_str = f"{fema_bfe:.2f} ft" if fema_bfe is not None else "N/A"

    cell_id_val = int(sel["cell_id"])
    st.markdown(f"**Cell:** {cell_id_val} | **FEMA BFE (100yr):** {bfe_str}")

    fig = go.Figure()
    all_y_values = []
    for label, data in aep_data.items():
        if not data:
            continue
        parsed = sorted(
            [(float(k), float(v)) for k, v in data.items() if v is not None and not pd.isna(v)],
            key=lambda item: item[0],
        )
        if not parsed:
            continue
        x, y = [p[0] for p in parsed], [p[1] for p in parsed]
        all_y_values.extend(y)
        style = COLOR_MAP.get(label, dict(color="gray", dash="solid", width=2))
        display_label = LABEL_MAP.get(label, label)
        fig.add_trace(go.Scatter(
            x=x, y=y, mode="lines+markers", name=display_label,
            line=dict(color=style["color"], dash=style["dash"], width=style["width"]),
            marker=dict(size=4),
        ))

    if fema_bfe is not None:
        fig.add_hline(
            y=fema_bfe, line_dash="dashdot", line_color="#9C27B0", line_width=2.5,
            annotation_text="FEMA 100-Yr BFE",  # value is in the header line above the chart
            annotation_position="top left", annotation_font=dict(size=ANNOTATION_PX, color="#9C27B0"),
        )

    # y-axis upper limit: 2 ft of headroom above whichever is higher — the
    # tallest curve value, or the FEMA BFE line if it's above the curves —
    # so nothing (including the FEMA line or its annotation) sits flush
    # against the top of the plot.
    y_candidates = list(all_y_values)
    if fema_bfe is not None:
        y_candidates.append(fema_bfe)
    if y_candidates:
        y_upper = max(y_candidates) + 2
        y_lower = min(y_candidates)
    else:
        y_upper, y_lower = None, None

    for rp in [10, 100, 500, 1000]:
        fig.add_vline(x=rp, line_dash="dash", line_color="gray", opacity=0.4)

    # Text sizes are larger than Plotly's defaults so axis titles, tick
    # labels and the legend stay legible in screenshots of the dashboard.
    # Colours are set on every text element, not just layout.font:
    # st.plotly_chart's Streamlit theme sets axis/legend text to gray at
    # the element level, which would override a layout-wide font colour.
    fig.update_layout(
        template="plotly_white",
        font=dict(size=TICK_PX, color=TEXT_COLOR),
        xaxis=dict(
            type="log", title=dict(text="Return Period (years)", font=dict(size=AXIS_TITLE_PX, color=TEXT_COLOR)),
            tickfont=dict(size=TICK_PX, color=TEXT_COLOR), tickangle=0,
            # Only a few labels: at this font size neighbours like 500/1000 or
            # 1000/5000 would overlap and Plotly would rotate every label to fit.
            range=[np.log10(1.5), np.log10(10000)],
            tickvals=[2, 10, 100, 1000],
            ticktext=["2", "10", "100", "1000"],
        ),
        yaxis=dict(
            title=dict(text="WSE (ft)", font=dict(size=AXIS_TITLE_PX, color=TEXT_COLOR)),
            tickfont=dict(size=TICK_PX, color=TEXT_COLOR),
            range=[y_lower, y_upper] if y_upper is not None else None,
        ),
        height=CHART_HEIGHT,
        margin=dict(l=10, r=10, t=LEGEND_TOP_PX, b=10),
        # Stacked legend in the top margin: at this font size a horizontal
        # one would overflow the column. Anchored at its bottom so it grows
        # upward, away from the plot.
        legend=dict(title=dict(text="Scenario", font=dict(size=LEGEND_PX, color=TEXT_COLOR)),
                    font=dict(size=LEGEND_PX, color=TEXT_COLOR),
                    orientation="v", y=1.02, yanchor="bottom", x=0.0, xanchor="left",
                    bgcolor="rgba(0,0,0,0)"),  # transparent: don't mask the plot frame
    )
    # Closed box around the plotting area (all four sides)
    frame = dict(showline=True, mirror=True, linecolor=TEXT_COLOR, linewidth=1)
    fig.update_xaxes(**frame)
    fig.update_yaxes(**frame)
    st.plotly_chart(fig, width='stretch')
    print(f"[TIMER] AEP plot build (JSON parse + plotly figure): "
          f"{time.perf_counter() - _t0_plot:.3f}s")

# -----------------------------------------------------------------------
# Footer disclaimer — outside col_map/col_plot, so it spans the full
# page width rather than being confined to one narrow column.
# -----------------------------------------------------------------------
st.markdown("---")
st.caption("**DRAFT — NOT FOR REDISTRIBUTION.** Not for decision making. © The Water Institute")
