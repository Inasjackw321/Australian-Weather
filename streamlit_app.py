"""
NWS-Style Australian Thunderstorm Forecast System
Advanced severe weather prediction and visualization platform
"""

import streamlit as st
import numpy as np
from datetime import datetime, timedelta
import plotly.graph_objects as go

# Import custom modules
from weather_data_generator import WeatherDataGenerator
from meteorological_calculations import MeteorologicalCalculations
from risk_assessment import RiskAssessment
from storm_tracking import StormTracker, NowcastEngine
from visualizations import WeatherVisualizations
from mesoscale_discussion import MesoscaleDiscussionGenerator

# Page configuration
st.set_page_config(
    page_title="Australian Severe Thunderstorm Prediction Center",
    page_icon="⛈️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for professional styling
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%);
        padding: 20px;
        border-radius: 10px;
        color: white;
        text-align: center;
        margin-bottom: 20px;
    }
    .risk-high {
        background-color: #FF00FF;
        color: white;
        padding: 10px;
        border-radius: 5px;
        font-weight: bold;
    }
    .risk-moderate {
        background-color: #FF0000;
        color: white;
        padding: 10px;
        border-radius: 5px;
        font-weight: bold;
    }
    .risk-enhanced {
        background-color: #FF9900;
        color: white;
        padding: 10px;
        border-radius: 5px;
        font-weight: bold;
    }
    .risk-slight {
        background-color: #FFFF00;
        color: black;
        padding: 10px;
        border-radius: 5px;
        font-weight: bold;
    }
    .risk-marginal {
        background-color: #66A366;
        color: white;
        padding: 10px;
        border-radius: 5px;
        font-weight: bold;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 15px;
        border-radius: 10px;
        border-left: 4px solid #1e3c72;
    }
    .warning-box {
        background-color: #ffebee;
        border-left: 4px solid #f44336;
        padding: 15px;
        border-radius: 5px;
        margin: 10px 0;
    }
    .watch-box {
        background-color: #fff3e0;
        border-left: 4px solid #ff9800;
        padding: 15px;
        border-radius: 5px;
        margin: 10px 0;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'data_cache' not in st.session_state:
    st.session_state.data_cache = None
if 'outlook_cache' not in st.session_state:
    st.session_state.outlook_cache = None
if 'storm_tracker' not in st.session_state:
    st.session_state.storm_tracker = StormTracker()
if 'nowcast_engine' not in st.session_state:
    st.session_state.nowcast_engine = NowcastEngine()
if 'data_seed' not in st.session_state:
    st.session_state.data_seed = np.random.randint(0, 10000)

# Main header
st.markdown("""
<div class="main-header">
    <h1>⛈️ AUSTRALIAN SEVERE THUNDERSTORM PREDICTION CENTER</h1>
    <p>Advanced NWS-Style Severe Weather Forecasting System</p>
</div>
""", unsafe_allow_html=True)

# Sidebar controls
st.sidebar.title("🎛️ Control Panel")
st.sidebar.markdown("---")

# Mode selection
forecast_mode = st.sidebar.radio(
    "Select Mode",
    ["Convective Outlook", "Nowcast", "Parameter Analysis", "Storm Tracking",
     "Mesoscale Discussion", "Watch/Warning Products"]
)

st.sidebar.markdown("---")

# Data generation controls
st.sidebar.subheader("⚙️ Data Controls")

if st.sidebar.button("🔄 Generate New Scenario", use_container_width=True):
    st.session_state.data_seed = np.random.randint(0, 10000)
    st.session_state.data_cache = None
    st.session_state.outlook_cache = None
    st.rerun()

grid_resolution = st.sidebar.slider("Grid Resolution", 50, 150, 100, 10)

# Forecast settings
outlook_day = st.sidebar.selectbox("Outlook Day", [1, 2, 3], index=0)

st.sidebar.markdown("---")
st.sidebar.info("""
**System Features:**
- SPC-style convective outlooks
- Real-time storm tracking
- Advanced parameter analysis
- Mesoscale discussions
- Watch/warning generation
- Professional NWS graphics
""")

# Generate or load data
@st.cache_data
def load_weather_data(seed, resolution):
    """Load weather data with caching"""
    generator = WeatherDataGenerator(grid_size=(resolution, resolution))
    data = generator.generate_complete_dataset(seed=seed)
    return data

@st.cache_data
def calculate_indices(data_dict):
    """Calculate meteorological indices with caching"""
    calc = MeteorologicalCalculations()
    return calc.calculate_composite_indices(data_dict)

# Load data
with st.spinner("Generating atmospheric data..."):
    data = load_weather_data(st.session_state.data_seed, grid_resolution)
    indices = calculate_indices({
        'cape': data['cape'],
        'shear': data['shear'],
        'helicity': data['helicity'],
        'temperature': data['temperature'],
        'dewpoint': data['dewpoint'],
        'pressure': data['pressure'],
        'lifted_index': data['lifted_index']
    })

# Generate outlook
if st.session_state.outlook_cache is None:
    outlook = RiskAssessment.generate_convective_outlook(
        data, indices, outlook_day=outlook_day
    )
    st.session_state.outlook_cache = outlook
else:
    outlook = st.session_state.outlook_cache

# Display current conditions banner
col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("Max CAPE", f"{np.max(data['cape']):.0f} J/kg",
             delta=None, delta_color="normal")

with col2:
    st.metric("Max Shear", f"{np.max(data['shear']):.0f} kt",
             delta=None, delta_color="normal")

with col3:
    risk_level = RiskAssessment.RISK_CATEGORIES[outlook['max_risk_level']]['name']
    st.metric("Maximum Risk", risk_level,
             delta=None, delta_color="normal")

with col4:
    st.metric("Active Storms", len(data['storm_cells']),
             delta=None, delta_color="normal")

st.markdown("---")

# Main content area based on selected mode
if forecast_mode == "Convective Outlook":
    st.header("📋 Day {} Convective Outlook".format(outlook_day))

    # Risk level banner
    max_risk_info = RiskAssessment.RISK_CATEGORIES[outlook['max_risk_level']]
    if outlook['max_risk_level'] >= 6:
        st.markdown(f'<div class="risk-high">⚠️ HIGH RISK - {max_risk_info["name"].upper()}</div>',
                   unsafe_allow_html=True)
    elif outlook['max_risk_level'] >= 5:
        st.markdown(f'<div class="risk-moderate">⚠️ MODERATE RISK - {max_risk_info["name"].upper()}</div>',
                   unsafe_allow_html=True)
    elif outlook['max_risk_level'] >= 4:
        st.markdown(f'<div class="risk-enhanced">⚠️ ENHANCED RISK - {max_risk_info["name"].upper()}</div>',
                   unsafe_allow_html=True)

    st.markdown("---")

    # Outlook summary
    st.subheader("Summary")
    st.text(outlook['summary'])

    st.markdown("---")

    # Categorical outlook maps
    st.subheader("Categorical Risk Areas")

    hazard_tabs = st.tabs(["Any Severe", "Tornado", "Wind", "Hail"])

    with hazard_tabs[0]:
        fig = WeatherVisualizations.create_convective_outlook_map(
            outlook, 'any_severe'
        )
        st.plotly_chart(fig, use_container_width=True)

    with hazard_tabs[1]:
        fig = WeatherVisualizations.create_convective_outlook_map(
            outlook, 'tornado'
        )
        st.plotly_chart(fig, use_container_width=True)

    with hazard_tabs[2]:
        fig = WeatherVisualizations.create_convective_outlook_map(
            outlook, 'wind'
        )
        st.plotly_chart(fig, use_container_width=True)

    with hazard_tabs[3]:
        fig = WeatherVisualizations.create_convective_outlook_map(
            outlook, 'hail'
        )
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    # Probability maps
    st.subheader("Probabilistic Forecasts")

    prob_tabs = st.tabs(["Tornado Probability", "Wind Probability",
                        "Hail Probability", "Any Severe"])

    with prob_tabs[0]:
        fig = WeatherVisualizations.create_probability_map(
            outlook['probabilities'], 'tornado', data['lons'], data['lats']
        )
        st.plotly_chart(fig, use_container_width=True)

    with prob_tabs[1]:
        fig = WeatherVisualizations.create_probability_map(
            outlook['probabilities'], 'wind', data['lons'], data['lats']
        )
        st.plotly_chart(fig, use_container_width=True)

    with prob_tabs[2]:
        fig = WeatherVisualizations.create_probability_map(
            outlook['probabilities'], 'hail', data['lons'], data['lats']
        )
        st.plotly_chart(fig, use_container_width=True)

    with prob_tabs[3]:
        fig = WeatherVisualizations.create_probability_map(
            outlook['probabilities'], 'any_severe', data['lons'], data['lats']
        )
        st.plotly_chart(fig, use_container_width=True)

elif forecast_mode == "Parameter Analysis":
    st.header("🔬 Atmospheric Parameter Analysis")

    # Parameter selection
    param_tabs = st.tabs([
        "CAPE", "Wind Shear", "Helicity", "Temperature", "Dewpoint",
        "STP", "SCP", "EHI", "Hail Parameter", "Wind Parameter"
    ])

    with param_tabs[0]:
        st.subheader("Convective Available Potential Energy (CAPE)")
        fig = WeatherVisualizations.create_parameter_map(
            data, 'cape', 'CAPE Analysis (J/kg)'
        )
        st.plotly_chart(fig, use_container_width=True)
        st.info("""
        **CAPE** measures atmospheric instability:
        - < 1000: Weak instability
        - 1000-2500: Moderate instability
        - 2500-4000: Strong instability
        - > 4000: Extreme instability
        """)

    with param_tabs[1]:
        st.subheader("0-6 km Bulk Wind Shear")
        fig = WeatherVisualizations.create_parameter_map(
            data, 'shear', 'Wind Shear Analysis (kt)'
        )
        st.plotly_chart(fig, use_container_width=True)
        st.info("""
        **Wind Shear** crucial for storm organization:
        - < 20 kt: Weak, disorganized storms
        - 20-40 kt: Organized multicells
        - 40-60 kt: Supercells likely
        - > 60 kt: Intense supercells/linear systems
        """)

    with param_tabs[2]:
        st.subheader("0-3 km Storm Relative Helicity")
        fig = WeatherVisualizations.create_parameter_map(
            data, 'helicity', 'Helicity Analysis (m²/s²)'
        )
        st.plotly_chart(fig, use_container_width=True)
        st.info("""
        **Helicity** indicates tornado potential:
        - < 100: Low tornado threat
        - 100-200: Moderate tornado threat
        - 200-400: Significant tornado threat
        - > 400: Strong tornado threat
        """)

    with param_tabs[3]:
        fig = WeatherVisualizations.create_parameter_map(
            data, 'temperature', 'Surface Temperature (°C)'
        )
        st.plotly_chart(fig, use_container_width=True)

    with param_tabs[4]:
        fig = WeatherVisualizations.create_parameter_map(
            data, 'dewpoint', 'Surface Dewpoint (°C)'
        )
        st.plotly_chart(fig, use_container_width=True)

    with param_tabs[5]:
        st.subheader("Significant Tornado Parameter")
        fig = WeatherVisualizations.create_composite_index_map(
            indices, 'stp', data['lons'], data['lats']
        )
        st.plotly_chart(fig, use_container_width=True)
        st.warning("""
        **STP > 1** indicates favorable conditions for significant tornadoes.
        Values > 4 suggest potential for violent tornadoes.
        """)

    with param_tabs[6]:
        st.subheader("Supercell Composite Parameter")
        fig = WeatherVisualizations.create_composite_index_map(
            indices, 'scp', data['lons'], data['lats']
        )
        st.plotly_chart(fig, use_container_width=True)
        st.warning("""
        **SCP > 1** indicates favorable supercell environment.
        Higher values suggest increased likelihood of long-lived supercells.
        """)

    with param_tabs[7]:
        st.subheader("Energy-Helicity Index")
        fig = WeatherVisualizations.create_composite_index_map(
            indices, 'ehi', data['lons'], data['lats']
        )
        st.plotly_chart(fig, use_container_width=True)

    with param_tabs[8]:
        st.subheader("Significant Hail Parameter")
        fig = WeatherVisualizations.create_composite_index_map(
            indices, 'hail', data['lons'], data['lats']
        )
        st.plotly_chart(fig, use_container_width=True)

    with param_tabs[9]:
        st.subheader("Severe Wind Parameter")
        fig = WeatherVisualizations.create_composite_index_map(
            indices, 'wind', data['lons'], data['lats']
        )
        st.plotly_chart(fig, use_container_width=True)

elif forecast_mode == "Storm Tracking":
    st.header("📡 Storm Cell Tracking & Analysis")

    # Update storm tracker
    nowcast = st.session_state.nowcast_engine.generate_nowcast(
        data['storm_cells'],
        datetime.now(),
        indices
    )

    # Current storm overview
    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Active Storms", nowcast['active_storms'])

    with col2:
        st.metric("Total Tracks", nowcast['total_tracks'])

    with col3:
        if nowcast['warnings']:
            st.metric("Warned Storms", len(nowcast['warnings']))
        else:
            st.metric("Warned Storms", 0)

    st.markdown("---")

    # Storm cell map
    st.subheader("Current Storm Positions")
    tracks = st.session_state.nowcast_engine.tracker.get_active_tracks()
    fig = WeatherVisualizations.create_storm_cell_map(
        data['storm_cells'], data['lons'], data['lats'], tracks
    )
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    # Individual storm details
    st.subheader("Individual Storm Cell Analysis")

    if data['storm_cells']:
        # Sort by intensity
        sorted_cells = sorted(
            data['storm_cells'],
            key=lambda x: x['intensity'],
            reverse=True
        )

        for i, cell in enumerate(sorted_cells[:5], 1):  # Top 5 storms
            with st.expander(
                f"Storm #{i} - {cell['type']} "
                f"({cell['lat']:.2f}°, {cell['lon']:.2f}°)"
            ):
                col1, col2, col3, col4 = st.columns(4)

                with col1:
                    st.metric("Type", cell['type'])
                    st.metric("Intensity", f"{cell['intensity']:.2f}")

                with col2:
                    st.metric("Max dBZ", f"{cell['max_dbz']:.1f}")
                    st.metric("Hail Size", f"{cell['hail_size']:.1f} in")

                with col3:
                    st.metric("Wind Gust", f"{cell['wind_gust']:.0f} mph")
                    st.metric("Speed", f"{cell['speed']:.0f} km/h")

                with col4:
                    st.metric("CAPE", f"{cell['cape']:.0f} J/kg")
                    st.metric("Shear", f"{cell['shear']:.0f} kt")

                if cell['tornado_prob'] > 0:
                    st.warning(
                        f"⚠️ Tornado Probability: {cell['tornado_prob']:.1%}"
                    )

                if cell['vrotation'] > 0.015:
                    st.error(
                        f"🌪️ Strong Rotation Detected: {cell['vrotation']:.4f} s⁻¹"
                    )

elif forecast_mode == "Nowcast":
    st.header("🎯 Nowcast (0-2 Hour Forecast)")

    # Generate nowcast
    nowcast = st.session_state.nowcast_engine.generate_nowcast(
        data['storm_cells'],
        datetime.now(),
        indices
    )

    # Threat assessment
    threat_assessment = RiskAssessment.assess_nowcast_threat(
        data['storm_cells'], indices
    )

    # Threat level banner
    threat_level = threat_assessment['threat_level']
    if threat_level == 'Extreme':
        st.error(f"⚠️⚠️⚠️ {threat_level.upper()} THREAT ⚠️⚠️⚠️")
    elif threat_level == 'High':
        st.error(f"⚠️ {threat_level.upper()} THREAT ⚠️")
    elif threat_level == 'Moderate':
        st.warning(f"⚠️ {threat_level.upper()} THREAT")
    elif threat_level == 'Marginal':
        st.info(f"ℹ️ {threat_level.upper()} THREAT")
    else:
        st.success(f"✓ {threat_level.upper()} THREAT")

    st.markdown("---")

    # Nowcast metrics
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Supercells", threat_assessment['supercells'])

    with col2:
        st.metric("Severe Storms", threat_assessment['severe_storms'])

    with col3:
        st.metric("Max Reflectivity", f"{threat_assessment['max_reflectivity']:.0f} dBZ")

    with col4:
        st.metric("Max Hail", f"{threat_assessment['max_hail']:.1f} in")

    st.markdown("---")

    # Warnings
    if nowcast['warnings']:
        st.subheader("⚠️ Warning Recommendations")
        for warning in nowcast['warnings']:
            st.markdown(f"""
            <div class="warning-box">
                <h4>{warning['type']} {warning['level']}</h4>
                <p><strong>Location:</strong> {warning['position'][0]:.2f}°, {warning['position'][1]:.2f}°</p>
                <p><strong>Motion:</strong> {warning['motion']['direction_deg']:.0f}° at {warning['motion']['speed_kmh']:.0f} km/h</p>
                <p><strong>Hazards:</strong></p>
                <ul>
                    <li>Tornado Risk: {'YES' if warning['hazards']['tornado'] else 'NO'}</li>
                    <li>Max Hail: {warning['hazards']['hail']:.1f} inches</li>
                    <li>Max Wind: {warning['hazards']['wind']:.0f} mph</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)

    # Impact timeline
    if nowcast['impact_timeline']:
        st.subheader("⏱️ Impact Timeline")
        timeline_data = []
        for event in nowcast['impact_timeline'][:10]:
            timeline_data.append({
                'Time': f"+{event['time_offset_minutes']} min",
                'Track ID': event['track_id'],
                'Location': f"{event['position'][0]:.2f}°, {event['position'][1]:.2f}°",
                'Threat Level': event['hazard_level']
            })

        if timeline_data:
            st.table(timeline_data)

elif forecast_mode == "Mesoscale Discussion":
    st.header("📰 Mesoscale Discussion")

    # Generate discussion
    discussion = MesoscaleDiscussionGenerator.generate_discussion(
        data, indices, outlook
    )

    # Display in formatted text box
    st.text_area("", discussion, height=600)

    st.markdown("---")

    # Key parameters table
    st.subheader("Key Environmental Parameters")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Instability Parameters**")
        st.metric("Maximum CAPE", f"{np.max(data['cape']):.0f} J/kg")
        st.metric("Mean CAPE", f"{np.mean(data['cape']):.0f} J/kg")
        st.metric("Min Lifted Index", f"{np.min(data['lifted_index']):.1f}°C")

    with col2:
        st.markdown("**Shear/Kinematics**")
        st.metric("Maximum Shear", f"{np.max(data['shear']):.0f} kt")
        st.metric("Maximum Helicity", f"{np.max(data['helicity']):.0f} m²/s²")
        st.metric("Maximum STP", f"{np.max(indices['stp']):.2f}")

elif forecast_mode == "Watch/Warning Products":
    st.header("📢 Watch & Warning Products")

    # Determine if watches should be issued
    max_stp = np.max(indices['stp'])
    max_scp = np.max(indices['scp'])

    st.subheader("Watch Probability Analysis")

    col1, col2 = st.columns(2)

    with col1:
        tornado_watch = RiskAssessment.calculate_watch_probability(
            indices, 'tornado'
        )
        st.metric("Tornado Watch Probability",
                 f"{np.max(tornado_watch['probability']):.0%}")

        if np.max(tornado_watch['probability']) > 0.4:
            st.markdown('<div class="watch-box">⚠️ TORNADO WATCH LIKELY</div>',
                       unsafe_allow_html=True)

    with col2:
        severe_watch = RiskAssessment.calculate_watch_probability(
            indices, 'severe'
        )
        st.metric("Severe Thunderstorm Watch Probability",
                 f"{np.max(severe_watch['probability']):.0%}")

        if np.max(severe_watch['probability']) > 0.4:
            st.markdown('<div class="watch-box">⚠️ SEVERE THUNDERSTORM WATCH LIKELY</div>',
                       unsafe_allow_html=True)

    st.markdown("---")

    # Generate watch text if appropriate
    if max_stp > 2 or max_scp > 2:
        st.subheader("Issued Watch Products")

        watch_type = "TORNADO" if max_stp > max_scp else "SEVERE THUNDERSTORM"

        analysis = {
            'max_cape': float(np.max(data['cape'])),
            'max_shear': float(np.max(data['shear'])),
            'max_risk': outlook['max_risk_level']
        }

        watch_text = MesoscaleDiscussionGenerator.generate_watch_text(
            watch_type, analysis
        )

        st.text_area("", watch_text, height=600)

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #666; padding: 20px;">
    <p><strong>Australian Severe Thunderstorm Prediction Center</strong></p>
    <p>Advanced NWS-Style Severe Weather Forecasting System</p>
    <p>Powered by Advanced Meteorological Algorithms & Machine Learning</p>
    <p><em>Valid Time: {}</em></p>
</div>
""".format(datetime.now().strftime('%Y-%m-%d %H:%M UTC')), unsafe_allow_html=True)
