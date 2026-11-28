from pathlib import Path
import sys

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st


# Make project modules accessible.

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from src.config import load_config
from src.propagation.channel_cache import load_channel_cache
from dashboard.forecasting_page import (
    render_traffic_forecasting,
)
from dashboard.planning_page import (
    render_capacity_planning,
)
from dashboard.agent_page import (
    render_ai_agent,
)
from dashboard.experiments_page import (
    render_research_experiments,
)


# --------------------------------------------------
# Page configuration
# --------------------------------------------------

st.set_page_config(
    page_title="RAN-GPT",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)


# --------------------------------------------------
# Load engineering data
# --------------------------------------------------

@st.cache_resource
def load_network():

    config = load_config(
        PROJECT_ROOT / "configs/network.yaml"
    )

    cache = load_channel_cache(
        cache_dir=(
            PROJECT_ROOT
            / "data/processed/channel_cache"
        ),
        config=config,
    )

    return config, cache


config, cache = load_network()


# --------------------------------------------------
# Sidebar
# --------------------------------------------------

with st.sidebar:

    st.title("📡 RAN-GPT")

    st.caption(
        "AI-assisted RAN capacity planning"
    )

    st.divider()

    st.markdown("### Navigation")

    page = st.radio(
        "Select page",
        [
            "Network Overview",
            "Traffic Forecasting",
            "Capacity Planning",
            "AI Agent",
            "Research Experiments",
        ],
        label_visibility="collapsed",
    )

    st.divider()

    st.markdown("### Simulation environment")

    st.write("Synthetic urban network")

    st.write("Propagation: Sionna PHY")

    st.write("Carrier frequency: 3.5 GHz")

    st.write("Bandwidth: 40 MHz")

    st.info(
        "Research prototype. "
        "No live network control."
    )


# --------------------------------------------------
# Interactive network topology
# --------------------------------------------------

def create_topology_figure(
    cache,
    config,
    show_users=True,
    show_candidates=True,
    show_labels=True,
    deployed_sites=None,
):

    deployed_sites = deployed_sites or []

    fig = go.Figure()

    zone_colors = {
        "residential": "#3B82F6",
        "office": "#A855F7",
        "commercial": "#F59E0B",
        "transport": "#10B981",
        "background": "#94A3B8",
    }

    user_positions = cache.user_positions

    station_positions = cache.station_positions

    station_ids = np.asarray(
        cache.station_ids
    )

    station_types = np.asarray(
        cache.station_types
    )

    # Plot users by traffic zone.

    if show_users:

        for zone, color in zone_colors.items():

            mask = cache.user_zones == zone

            fig.add_trace(
                go.Scattergl(
                    x=user_positions[mask, 0],
                    y=user_positions[mask, 1],
                    mode="markers",
                    name=zone.capitalize(),
                    text=np.asarray(
                        cache.user_ids
                    )[mask],
                    marker=dict(
                        size=6,
                        color=color,
                        opacity=0.65,
                    ),
                    hovertemplate=(
                        "User: %{text}<br>"
                        f"Zone: {zone}<br>"
                        "X: %{x:.1f} m<br>"
                        "Y: %{y:.1f} m"
                        "<extra></extra>"
                    ),
                )
            )

    # Plot candidate small-cell sites.

    candidate_mask = (
        (station_types == "small")
        & ~np.isin(
            station_ids,
            deployed_sites,
        )
    )

    if show_candidates:

        fig.add_trace(
            go.Scatter(
                x=station_positions[
                    candidate_mask, 0
                ],
                y=station_positions[
                    candidate_mask, 1
                ],
                mode=(
                    "markers+text"
                    if show_labels
                    else "markers"
                ),
                name="Candidate small cells",
                text=station_ids[candidate_mask],
                textposition="top center",
                marker=dict(
                    size=12,
                    symbol="square-open",
                    color="#64748B",
                    line=dict(width=2),
                ),
                hovertemplate=(
                    "Candidate: %{text}<br>"
                    "X: %{x:.1f} m<br>"
                    "Y: %{y:.1f} m"
                    "<extra></extra>"
                ),
            )
        )

    # Plot macro base stations.

    macro_mask = station_types == "macro"

    fig.add_trace(
        go.Scatter(
            x=station_positions[macro_mask, 0],
            y=station_positions[macro_mask, 1],
            mode=(
                "markers+text"
                if show_labels
                else "markers"
            ),
            name="Macro base stations",
            text=station_ids[macro_mask],
            textposition="top center",
            marker=dict(
                size=18,
                symbol="triangle-up",
                color="#EF4444",
                line=dict(
                    width=1.5,
                    color="white",
                ),
            ),
            hovertemplate=(
                "Macro cell: %{text}<br>"
                "X: %{x:.1f} m<br>"
                "Y: %{y:.1f} m"
                "<extra></extra>"
            ),
        )
    )

    # Plot deployed small cells.
    # This will also be used on the planning page.

    deployed_mask = np.isin(
        station_ids,
        deployed_sites,
    )

    if deployed_mask.any():

        fig.add_trace(
            go.Scatter(
                x=station_positions[
                    deployed_mask, 0
                ],
                y=station_positions[
                    deployed_mask, 1
                ],
                mode="markers+text",
                name="Deployed small cells",
                text=station_ids[deployed_mask],
                textposition="top center",
                marker=dict(
                    size=18,
                    symbol="square",
                    color="#22C55E",
                    line=dict(
                        width=2,
                        color="white",
                    ),
                ),
                hovertemplate=(
                    "Deployed site: %{text}<br>"
                    "X: %{x:.1f} m<br>"
                    "Y: %{y:.1f} m"
                    "<extra></extra>"
                ),
            )
        )

    fig.update_layout(
        height=650,
        margin=dict(
            l=20,
            r=20,
            t=20,
            b=20,
        ),
        xaxis=dict(
            title="X coordinate (m)",
            range=[
                0,
                config.area.width_m,
            ],
            showgrid=True,
        ),
        yaxis=dict(
            title="Y coordinate (m)",
            range=[
                0,
                config.area.height_m,
            ],
            scaleanchor="x",
            scaleratio=1,
            showgrid=True,
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
        ),
        hovermode="closest",
    )

    return fig


# --------------------------------------------------
# Network overview page
# --------------------------------------------------

def render_network_overview():

    st.title("Network Digital Twin")

    st.caption(
        "Interactive visualization of the "
        "synthetic urban radio access network."
    )

    macro_count = len(
        cache.macro_station_ids
    )

    candidate_count = len(
        cache.small_station_ids
    )

    los_percentage = (
        np.mean(cache.is_los) * 100
    )

    # Main network metrics.

    c1, c2, c3, c4, c5 = st.columns(5)

    c1.metric(
        "Users",
        cache.num_users,
    )

    c2.metric(
        "Macro cells",
        macro_count,
    )

    c3.metric(
        "Candidate sites",
        candidate_count,
    )

    c4.metric(
        "Cached radio links",
        f"{cache.num_links:,}",
    )

    c5.metric(
        "LOS links",
        f"{los_percentage:.2f}%",
    )

    st.divider()

    map_column, details_column = st.columns(
        [3, 1]
    )

    with details_column:

        st.subheader("Map controls")

        show_users = st.checkbox(
            "Show users",
            value=True,
        )

        show_candidates = st.checkbox(
            "Show candidate sites",
            value=True,
        )

        show_labels = st.checkbox(
            "Show station labels",
            value=True,
        )

        st.divider()

        st.subheader("Radio configuration")

        st.write(
            f"Frequency: "
            f"{config.radio.carrier_frequency_hz / 1e9:.1f} GHz"
        )

        st.write(
            f"Bandwidth: "
            f"{config.radio.bandwidth_hz / 1e6:.0f} MHz"
        )

        st.write(
            f"Subcarrier spacing: "
            f"{config.radio.subcarrier_spacing_hz / 1000:.0f} kHz"
        )

        st.write(
            f"PRBs per cell: "
            f"{config.radio.num_prbs}"
        )

        st.write(
            f"PRB bandwidth: "
            f"{config.radio.prb_bandwidth_hz / 1000:.0f} kHz"
        )

        st.write(
            f"Macro transmit power: "
            f"{config.macro_cells.transmit_power_dbm:.0f} dBm"
        )

        st.write(
            f"Small-cell transmit power: "
            f"{config.small_cells.transmit_power_dbm:.0f} dBm"
        )

        st.write(
            f"Baseline PRBs: "
            f"{macro_count * config.radio.num_prbs}"
        )

    with map_column:

        figure = create_topology_figure(
            cache=cache,
            config=config,
            show_users=show_users,
            show_candidates=show_candidates,
            show_labels=show_labels,
        )

        st.plotly_chart(
            figure,
            use_container_width=True,
        )

    st.divider()

    left, right = st.columns(2)

    # Population distribution.

    with left:

        st.subheader("User distribution")

        zones, counts = np.unique(
            cache.user_zones,
            return_counts=True,
        )

        population_figure = go.Figure(
            go.Bar(
                x=zones,
                y=counts,
                marker_color="#3B82F6",
                text=counts,
                textposition="outside",
            )
        )

        population_figure.update_layout(
            height=330,
            xaxis_title="Traffic zone",
            yaxis_title="Number of users",
            margin=dict(
                l=20,
                r=20,
                t=20,
                b=20,
            ),
        )

        st.plotly_chart(
            population_figure,
            use_container_width=True,
        )

    # Propagation conditions.

    with right:

        st.subheader("Propagation conditions")

        num_los = int(
            np.sum(cache.is_los)
        )

        num_nlos = (
            cache.num_links - num_los
        )

        propagation_figure = go.Figure(
            go.Pie(
                labels=["LOS", "NLOS"],
                values=[num_los, num_nlos],
                hole=0.55,
                marker=dict(
                    colors=[
                        "#22C55E",
                        "#64748B",
                    ]
                ),
            )
        )

        propagation_figure.update_layout(
            height=330,
            margin=dict(
                l=20,
                r=20,
                t=20,
                b=20,
            ),
        )

        st.plotly_chart(
            propagation_figure,
            use_container_width=True,
        )

    # Infrastructure table.

    st.subheader("Infrastructure inventory")

    infrastructure = pd.DataFrame({
        "Station ID": cache.station_ids,
        "Type": cache.station_types,
        "X (m)": cache.station_positions[:, 0],
        "Y (m)": cache.station_positions[:, 1],
        "Height (m)": cache.station_positions[:, 2],
        "Transmit power (dBm)":
            cache.station_transmit_power_dbm,
        "Available PRBs":
            cache.station_num_prbs,
    })

    st.dataframe(
        infrastructure.round(2),
        use_container_width=True,
        hide_index=True,
    )

    st.caption(
        "Data source: RAN-GPT synthetic topology "
        "and cached Sionna PHY channel simulations. "
        "This is not a measured commercial network."
    )

#Page Routing

if page == "Network Overview":

    render_network_overview()

elif page == "Traffic Forecasting":

    render_traffic_forecasting()

elif page == "Capacity Planning":

    render_capacity_planning(
        cache=cache,
        config=config,
        topology_function=create_topology_figure,
    )

elif page == "AI Agent":

    render_ai_agent(
        cache=cache,
        config=config,
        topology_function=create_topology_figure,
    )

elif page == "Research Experiments":

    render_research_experiments()