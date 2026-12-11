import json
import time
import urllib.request
from io import BytesIO

import folium
import geopandas as gpd
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from folium.plugins import FastMarkerCluster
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

# Bump DATA_VERSION whenever dashboard_data_lw.parquet changes: load_data is
# cached by URL, so a new query string forces a fresh download (and skips
# GitHub's CDN copy of the old file).
DATA_VERSION = "2026-12-11-ntc-combined"
DATA_URL = ("https://raw.githubusercontent.com/akhalid-twi/dashboards/main/"
            f"lwi-aep-comparison-dashboard/assets/dashboard_data_lw.parquet?v={DATA_VERSION}")
FEMA_URL = "https://github.com/akhalid-twi/dashboards/raw/main/lwi-aep-comparison-dashboard/assets/fema_zones.parquet"  # set to None to skip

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
    with urllib.request.urlopen(url) as response:
        gdf = gpd.read_parquet(BytesIO(response.read()))
    gdf = gdf.dropna(subset=["lat", "lon"])
    gdf = gdf[np.isfinite(gdf["lat"]) & np.isfinite(gdf["lon"])]
    return gdf


with _Timer("load_data (dashboard_data.parquet)"):
    gdf = load_data(DATA_URL)


@st.cache_resource
def build_spatial_tree(lats: np.ndarray, lons: np.ndarray):
    coords_rad = np.radians(np.column_stack([lats, lons]))
    return BallTree(coords_rad, metric="haversine")


with _Timer("build_spatial_tree"):
    tree = build_spatial_tree(gdf["lat"].values, gdf["lon"].values)


@st.cache_data
def load_fema_layer(url):
    """
    Loads the lightweight, merged FEMA flood-zone layer (built once,
    offline, via extract_dashboard_data.py) — dissolved down to just 2
    shapes (A-type zones, V-type zones) with BFE_min/BFE_max as a summary
    range per zone type. Vector rendering is cheap at this scale (2
    polygons, not thousands), so no raster/image-overlay trick is needed
    here. Makes NO live calls to FEMA's NFHL REST service — this fetches
    a static file from your own GitHub repo, not hazards.fema.gov.
    """
    if url is None:
        return None
    try:
        with urllib.request.urlopen(url) as response:
            fema_gdf = gpd.read_parquet(BytesIO(response.read()))
        if fema_gdf.crs != "EPSG:4326":
            fema_gdf = fema_gdf.to_crs(epsg=4326)
        return json.loads(fema_gdf.to_json())
    except Exception as e:
        st.warning(f"Could not load FEMA zones parquet: {e}")
        return None


with _Timer("load_fema_layer"):
    fema_geojson = load_fema_layer(FEMA_URL)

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
- **Non-TC Compound AEP** — synthetic non-tropical events (rainfall, discharge, coastal stage), run on
  HEC-RAS per subregion; each point uses its own subregion.
- **Combined Compound AEP** — TC Compound and Non-TC Compound combined as independent sources into one annual
  exceedance curve.

**FEMA Flood Zones** (layer control, top-right of the map) shows A/V zone extents with a BFE range;
click a point to see its specific 100-yr BFE as a reference line on the plot.
        """
    )
    if st.button("I understand, continue"):
        st.session_state.seen_disclaimer_dialog = True
        st.rerun()


if not st.session_state.seen_disclaimer_dialog:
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

- **Non-TC Compound AEP** — synthetic non-tropical events (frontal and convective rainfall, river discharge,
  coastal stage), run on HEC-RAS separately for each of the four subregions (West, Central,
  Southeast, Northeast). Each point shows the curve of the subregion it lies in.

- **Combined Compound AEP** — TC Compound and Non-TC Compound treated as independent sources: the annual chance of
  exceeding a water level is 1 − (1 − P<sub>TC</sub>) × (1 − P<sub>Non-TC</sub>). It is never below
  either curve and mostly follows TC at the longer return periods.

**FEMA Flood Zones** (layer control, top-right) shows A/V zone extents with a BFE range; click a
point to see its specific 100-yr BFE as a reference line on the plot.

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
- **Non-TC Compound AEP** — synthetic non-tropical events (rainfall, discharge, coastal stage), run on HEC-RAS per subregion
- **Combined Compound AEP** — TC Compound and Non-TC Compound combined as independent sources (dashed)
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
with col_map, st.container(key="map_frame"):
    with _Timer("build map"):
        m = folium.Map(location=DEFAULT_MAP_CENTER, zoom_start=DEFAULT_MAP_ZOOM, tiles="OpenStreetMap")

        if fema_geojson:
            def style_fema(feature):
                zone_type = str(feature["properties"].get("zone_type", ""))
                color = "#8E24AA" if zone_type == "V" else "#0288D1"
                return {"fillColor": color, "color": color, "weight": 1, "fillOpacity": 0.4}

            folium.GeoJson(
                fema_geojson,
                name="FEMA Flood Zones",
                style_function=style_fema,
                tooltip=folium.GeoJsonTooltip(
                    fields=["zone_type", "BFE_min", "BFE_max"],
                    aliases=["Zone type:", "BFE min (ft):", "BFE max (ft):"],
                    localize=True,
                ),
                show=False,  # off by default — toggle on via the layer control (top-right)
            ).add_to(m)

        data_points = [[float(lat), float(lon)] for lat, lon in zip(gdf["lat"], gdf["lon"])]
        callback_js = """
        function (row) {
            var marker = L.circleMarker(new L.LatLng(row[0], row[1]), {
                radius: 2, fillColor: '#000000', color: '#000000', weight: 0.4, fillOpacity: 0.3
            });
            return marker;
        };
        """
        # disableClusteringAtZoom=1 keeps FastMarkerCluster's fast JS-side
        # marker creation (still much lighter than 25k individual Python
        # folium.Marker objects) but tells the underlying clustering library
        # to never actually group points into numbered bubbles — every
        # point renders individually at any zoom level instead of hiding
        # behind a cluster count.
        FastMarkerCluster(
            data=data_points,
            callback=callback_js,
            name="Sampled RAS cells",
            options={
                'disableClusteringAtZoom': 1,
                'spiderfyOnMaxZoom': False,
                'zoomToBoundsOnClick': False,
            },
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
aep_raw = selected_row["aep"]
aep_data = json.loads(aep_raw) if isinstance(aep_raw, str) else aep_raw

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
