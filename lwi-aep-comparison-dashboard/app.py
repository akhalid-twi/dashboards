import json
import time
import urllib.request
from io import BytesIO

import folium
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from branca.element import Template
from sklearn.neighbors import BallTree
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

# Bump DATA_VERSION whenever an asset changes: load_data is cached by URL,
# so a new query string forces a fresh download (and skips GitHub's CDN copy).
DATA_VERSION = "2026-12-11-slim"
ASSET_BASE = "https://raw.githubusercontent.com/akhalid-twi/dashboards/main/lwi-aep-comparison-dashboard/assets/"
DATA_URL = f"{ASSET_BASE}dashboard_data_lw.parquet?v={DATA_VERSION}"
OVERLAYS_URL = f"{ASSET_BASE}overlays.json?v={DATA_VERSION}"
# PNG overlays are fetched by the BROWSER only when their layer is switched
# on (layer control, top-right), so they add nothing to page load or clicks.
FEMA_PNG_URL = f"{ASSET_BASE}fema_zones.png?v={DATA_VERSION}"
WET100_PNG_URL = f"{ASSET_BASE}combined_100yr_wet.png?v={DATA_VERSION}"
N_MESH_CELLS = 1_009_397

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
TEXT_COLOR = "#1A1A1A"     # near-black chart text, legible in screenshots
DEFAULT_MAP_ZOOM = 10

# -----------------------------------------------------------------------
# Session state
# -----------------------------------------------------------------------
if "selected_idx" not in st.session_state:
    st.session_state.selected_idx = 0
if "map_center" not in st.session_state:
    st.session_state.map_center = DEFAULT_MAP_CENTER
if "map_zoom" not in st.session_state:
    st.session_state.map_zoom = DEFAULT_MAP_ZOOM

# -----------------------------------------------------------------------
# Load data (cached — this part is genuinely safe to cache, since it's
# read-only data with no mutation risk)
#
# Fetches raw bytes via urllib and hands geopandas a BytesIO buffer,
# rather than passing a URL string straight into gpd.read_parquet(). The
# latter routes through pyarrow's filesystem/URI resolution, which kept
# throwing ArrowInvalid regardless of the URL — fetching bytes first
# sidesteps that resolution entirely, since geopandas just reads from an
# in-memory buffer at that point, not a path it has to interpret.
# -----------------------------------------------------------------------
@st.cache_data
def load_data(url):
    """Slim table: cell_id, lat, lon, wet_pct, fema_bfe and one float32 column
    per curve point, named '<scenario>|<return period>' (WSE, ft NAVD88)."""
    with urllib.request.urlopen(url) as response:
        df = pd.read_parquet(BytesIO(response.read()))
    df = df[np.isfinite(df["lat"]) & np.isfinite(df["lon"])].reset_index(drop=True)
    return df


@st.cache_data
def curve_columns(columns):
    """{scenario: [(rp, column name), ...]} sorted by return period."""
    out = {}
    for c in columns:
        if "|" in c:
            key, rp = c.split("|")
            out.setdefault(key, []).append((float(rp), c))
    return {k: sorted(v) for k, v in out.items()}


@st.cache_data
def load_overlays(url):
    with urllib.request.urlopen(url) as response:
        return json.loads(response.read())


with _Timer("load_data (dashboard_data.parquet)"):
    gdf = load_data(DATA_URL)
    CURVES = curve_columns(tuple(gdf.columns))
    OVERLAYS = load_overlays(OVERLAYS_URL)


@st.cache_resource
def build_spatial_tree(lats: np.ndarray, lons: np.ndarray):
    coords_rad = np.radians(np.column_stack([lats, lons]))
    return BallTree(coords_rad, metric="haversine")


with _Timer("build_spatial_tree"):
    tree = build_spatial_tree(gdf["lat"].values, gdf["lon"].values)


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
period — at sampled coastal model points, alongside FEMA's regulatory flood elevations.

**TC** = Tropical Cyclone; **Non-TC** = non-tropical events.

- **TC Surge AEP (CPRA)** — surge + discharge + wind + no rainfall (645 CPRA ADCIRC storms rerun
  in HEC-RAS).
- **TC Compound AEP** — surge + discharge + wind + rainfall runoff (10,000 runs, optimally sampled,
  ran on HEC-RAS).
- **Non-TC Compound AEP** — surge + discharge + wind + rainfall runoff from synthetic non-tropical
  events, run on HEC-RAS per subregion; each point uses its own subregion.
- **Combined Compound AEP** — TC Compound and Non-TC Compound combined as independent sources into one
  annual exceedance curve.

**Points** — 25,000 of the model's 1,009,397 cells (2.5 %), randomly sampled across the domain from cells wetted by at least 1 % of the CPRA storms. A click snaps to the nearest point.

**Map layers** (layer control, top-right): FEMA A/V flood zones with their BFE range, and the Combined
Compound 100-yr wetted area. Both are off by default. Click a point to see its 100-yr FEMA BFE as a
reference line on the plot.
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
period — at sampled coastal model points, alongside FEMA's regulatory flood elevations.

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

**Points** — 25,000 of the model's 1,009,397 HEC-RAS cells (2.5 %). They are a random
sample of the cells wetted by at least 1 % of the CPRA storms (dry upland cells are left out), with
the same share of cells drawn from every square of a 120 x 120 grid over the domain, so areas with
a finer mesh (channels, levees, urban areas) have more points. Clicking the map
selects the nearest point.

**Map layers** (layer control, top-right, off by default, loaded only when switched on):
- **FEMA flood zones** — A (blue) and V (purple) zone extents, with the BFE range in the layer name.
  The plot header shows the 100-yr BFE at the selected point.
- **Combined Compound 100-yr wetted area** — full mesh, cells with at least half their area under
  the Combined Compound 100-yr water level (includes permanent water).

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
**TC** = Tropical Cyclone; **Non-TC** = non-tropical events. Click a point on the map to compare:
- **TC Surge AEP (CPRA)** — surge + discharge + wind + no rainfall (645 CPRA ADCIRC storms rerun in HEC-RAS)
- **TC Compound AEP** — surge + discharge + wind + rainfall runoff (10,000 runs, optimally sampled, ran on HEC-RAS)
- **Non-TC Compound AEP** — surge + discharge + wind + rainfall runoff from synthetic non-tropical events, run on HEC-RAS per subregion
- **Combined Compound AEP** — TC Compound and Non-TC Compound combined as independent sources (dashed)

**Points** — 25,000 of the model's 1,009,397 cells (2.5 %), randomly sampled across the domain from cells wetted by at least 1 % of the CPRA storms. A click snaps to the nearest point. FEMA zones and the Combined 100-yr wetted area are in the layer control (top-right).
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
if "aep_interactive_map" in st.session_state and st.session_state["aep_interactive_map"]:
    last_click = st.session_state["aep_interactive_map"].get("last_clicked")
    if last_click:
        lat_click, lon_click = last_click["lat"], last_click["lng"]
        dist, idx = tree.query([[np.radians(lat_click), np.radians(lon_click)]], k=1)
        nearest_idx = idx[0][0]
        distance_m = dist[0][0] * 6371000
        if distance_m < 2500 and st.session_state.selected_idx != nearest_idx:
            st.session_state.selected_idx = nearest_idx
            clicked_row = gdf.iloc[nearest_idx]
            st.session_state.map_center = [float(clicked_row["lat"]), float(clicked_row["lon"])]
            st.session_state.map_zoom = 14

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
class CanvasPoints(folium.map.Layer):
    """All sampled cells as small circles on ONE canvas (no per-point DOM
    nodes, no clustering library). Non-interactive, so a click falls through
    to the map and is snapped to the nearest cell in Python."""
    _template = Template("""
{% macro script(this, kwargs) %}
var {{ this.get_name() }} = (function () {
    var r = L.canvas({padding: 0.5}), g = L.layerGroup(), d = {{ this.coords }};
    for (var i = 0; i < d.length; i += 2) {
        L.circleMarker([d[i], d[i + 1]], {renderer: r, radius: 2, color: '#000', weight: 0.4,
            fillColor: '#000', fillOpacity: 0.35, interactive: false}).addTo(g);
    }
    return g;
})();
{% if this.show %}{{ this.get_name() }}.addTo({{ this._parent.get_name() }});{% endif %}
{% endmacro %}
""")

    def __init__(self, lats, lons, name):
        super().__init__(name=name, overlay=True, control=True, show=True)
        self._name = "CanvasPoints"
        flat = np.column_stack([np.round(lats, 5), np.round(lons, 5)]).ravel()
        self.coords = "[" + ",".join(f"{v:.5f}" for v in flat) + "]"


with col_map, st.container(key="map_frame"):
    with _Timer("build map"):
        m = folium.Map(location=DEFAULT_MAP_CENTER, zoom_start=DEFAULT_MAP_ZOOM, tiles="OpenStreetMap",
                       prefer_canvas=True)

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

        n_pts = len(gdf)
        CanvasPoints(
            gdf["lat"].to_numpy(), gdf["lon"].to_numpy(),
            name=f"Sampled model cells ({n_pts:,} of {N_MESH_CELLS:,}, "
                 f"{100 * n_pts / N_MESH_CELLS:.1f} %)",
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
        selected_row = gdf.iloc[st.session_state.selected_idx]
        folium.Marker(
            location=[float(selected_row["lat"]), float(selected_row["lon"])],
            popup=f"Cell: {selected_row.get('cell_id', st.session_state.selected_idx)}",
            icon=folium.Icon(color="red", icon="info-sign"),
        ).add_to(fg_selected)

    with _Timer("st_folium render (browser round-trip)"):
        map_data = st_folium(
            m,
            center=st.session_state.map_center,
            zoom=st.session_state.map_zoom,
            feature_group_to_add=fg_selected,
            width='stretch',
            height=MAP_HEIGHT,
            returned_objects=["last_clicked"],
            key="aep_interactive_map",
        )

# -----------------------------------------------------------------------
# Handle a click from THIS run
# -----------------------------------------------------------------------
if map_data and map_data.get("last_clicked"):
    lat_click, lon_click = map_data["last_clicked"]["lat"], map_data["last_clicked"]["lng"]
    dist, idx = tree.query([[np.radians(lat_click), np.radians(lon_click)]], k=1)
    nearest_idx = idx[0][0]
    distance_m = dist[0][0] * 6371000
    if distance_m < 2500 and st.session_state.selected_idx != nearest_idx:
        st.session_state.selected_idx = nearest_idx
        clicked_row = gdf.iloc[nearest_idx]
        st.session_state.map_center = [float(clicked_row["lat"]), float(clicked_row["lon"])]
        st.session_state.map_zoom = 14

# -----------------------------------------------------------------------
# AEP comparison plot (right column)
# -----------------------------------------------------------------------
selected_row = gdf.iloc[st.session_state.selected_idx]
aep_data = {key: {rp: selected_row[c] for rp, c in cols} for key, cols in CURVES.items()}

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

    cell_id_val = selected_row.get("cell_id", st.session_state.selected_idx)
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
