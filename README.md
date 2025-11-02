# ⛈️ Australian Severe Thunderstorm Prediction Center

An advanced, NWS-style severe weather forecasting and visualization system built with Streamlit. This comprehensive platform generates realistic thunderstorm forecasts and professional meteorological graphics similar to the National Weather Service Storm Prediction Center.

## 🌟 Features

### Convective Outlooks
- **SPC-style risk categories**: Marginal, Slight, Enhanced, Moderate, and High risk levels
- **Probabilistic forecasts**: Tornado, wind, and hail probability maps
- **Day 1-3 outlook products**: Multi-day severe weather forecasts
- **Automated risk assessment**: Machine-generated categorical outlooks

### Storm Tracking & Nowcasting
- **Real-time storm cell tracking**: Advanced algorithms track individual thunderstorm cells
- **Storm evolution prediction**: Forecast storm intensity trends and movement
- **Warning generation**: Automated tornado and severe thunderstorm warning recommendations
- **Impact timeline**: Minute-by-minute forecast of when/where impacts will occur

### Meteorological Analysis
- **Advanced parameter visualization**: CAPE, wind shear, helicity, temperature, dewpoint
- **Composite indices**: STP (Significant Tornado Parameter), SCP (Supercell Composite), EHI, and more
- **Professional contour maps**: NWS-quality graphics with labeled contours
- **Multi-parameter analysis**: Comprehensive environmental assessment

### Mesoscale Discussions
- **Automated discussion generation**: Detailed meteorological analysis
- **Watch recommendations**: Tornado and severe thunderstorm watch probabilities
- **Environmental summaries**: Analysis of instability, shear, and kinematics
- **Threat assessment**: Specific hazard evaluation (tornadoes, hail, wind)

### Watch & Warning Products
- **Watch issuance probability**: Calculated likelihood of watch box issuance
- **Formatted watch text**: Professional watch products with hazard details
- **Warning recommendations**: Cell-by-cell warning criteria assessment
- **Multi-hazard analysis**: Combined tornado, hail, and wind threat evaluation

## 🏗️ System Architecture

### Core Modules

#### `weather_data_generator.py`
Generates realistic atmospheric conditions including:
- CAPE fields with multiple scales of variation
- Wind shear patterns with jet stream influences
- Storm-relative helicity with corridor structures
- Temperature and dewpoint distributions
- Individual storm cell properties and behavior

#### `meteorological_calculations.py`
Implements professional meteorological formulas:
- Significant Tornado Parameter (STP)
- Supercell Composite Parameter (SCP)
- Energy-Helicity Index (EHI)
- Significant Hail Parameter (SHIP)
- Bulk Richardson Number (BRN)
- Storm mode classification algorithms

#### `risk_assessment.py`
SPC-style severe weather risk assessment:
- Categorical risk determination (6-level system)
- Probabilistic hazard forecasting
- Risk area identification and characterization
- Coverage statistics and outbreak potential
- Mesoscale discussion content generation

#### `storm_tracking.py`
Advanced storm cell tracking system:
- Multi-frame cell association
- Motion vector calculation
- Intensity trend analysis
- Future position prediction
- Warning criteria evaluation

#### `visualizations.py`
Professional weather graphics:
- SPC-style convective outlook maps
- Probability contour plots
- Parameter analysis with labeled levels
- Storm cell radar-style displays
- Multi-panel dashboard layouts

#### `mesoscale_discussion.py`
Automated meteorological discussion generation:
- Synoptic setup analysis
- Instability and shear discussion
- Specific threat assessment
- Watch recommendation text
- Professional formatting

## 🚀 Installation

### Requirements
- Python 3.11+
- Streamlit 1.28+
- NumPy, Pandas, Matplotlib, Plotly
- SciPy, scikit-learn
- MetPy for meteorological calculations

### Setup

1. Clone the repository:
```bash
git clone https://github.com/yourusername/Australian-Weather.git
cd Australian-Weather
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Run the application:
```bash
streamlit run streamlit_app.py
```

The application will open in your default web browser at `http://localhost:8501`.

## 📊 Usage

### Navigation

The application features six main modes accessible from the sidebar:

1. **Convective Outlook**: View day 1-3 severe weather outlooks with categorical risk areas and probability maps
2. **Nowcast**: 0-2 hour short-term forecasts with warning recommendations
3. **Parameter Analysis**: Detailed atmospheric parameter visualization and analysis
4. **Storm Tracking**: Individual storm cell tracking with motion vectors and predictions
5. **Mesoscale Discussion**: Automated meteorological discussions with environmental analysis
6. **Watch/Warning Products**: Watch probability analysis and formatted watch products

### Controls

- **Generate New Scenario**: Creates a new random weather scenario
- **Grid Resolution**: Adjusts the resolution of atmospheric data grids
- **Outlook Day**: Selects Day 1, 2, or 3 outlook period

## 🎨 Visualization Types

### Risk Maps
- Color-coded categorical outlooks (SPC standard colors)
- Contoured risk boundaries
- Multi-hazard displays

### Probability Maps
- Graduated probability contours (2%, 5%, 10%, 15%, 30%, 45%, 60%)
- Heat map overlay showing probability distributions
- Individual hazard breakdown

### Parameter Maps
- Filled contours with labeled levels
- Professional color schemes
- Meteorologically relevant thresholds

### Storm Cell Displays
- Radar-style storm positions
- Size scaled by intensity
- Color coded by storm type
- Motion vectors and tracks

## 🔬 Technical Details

### Meteorological Algorithms

The system implements industry-standard severe weather forecasting algorithms:

- **STP Calculation**: Combines CAPE, shear, helicity, and lifted index to assess tornado potential
- **SCP Calculation**: Evaluates supercell favorability using instability and shear parameters
- **Risk Categorization**: Applies SPC thresholds to determine categorical risk levels
- **Cell Tracking**: Uses distance-based association with Hungarian algorithm principles
- **Nowcast Extrapolation**: Linear extrapolation of storm motion with environmental considerations

### Data Generation

Weather data is procedurally generated using:
- Multi-scale noise functions for realistic spatial variability
- Gaussian filtering for smooth, meteorologically plausible fields
- Hotspot/maxima placement for severe weather environments
- Physical constraints on parameter ranges

### Performance Optimization

- Data caching with Streamlit's `@st.cache_data`
- Efficient NumPy array operations
- Lazy loading of visualization components
- Session state management for persistent tracking

## 📈 Example Use Cases

1. **Education**: Teaching severe weather meteorology and forecasting
2. **Training**: Practice interpreting weather products and parameters
3. **Research**: Testing forecast visualization techniques
4. **Demonstrations**: Showing NWS forecast products to the public
5. **Development**: Prototyping new severe weather algorithms

## 🎯 Future Enhancements

Potential additions:
- Real weather data integration (API connections)
- Machine learning-based forecasting
- Ensemble forecast products
- Mobile-responsive design
- Historical case study library
- Interactive parameter tuning
- Export functionality for graphics
- Multi-user collaboration features

## 📝 Technical Requirements

### Minimum System Requirements
- 4GB RAM
- Modern web browser (Chrome, Firefox, Safari, Edge)
- Internet connection (for initial load)

### Recommended
- 8GB+ RAM for higher resolution grids
- Multi-core CPU for faster data generation
- High-resolution display for detailed graphics

## 🤝 Contributing

This is an advanced meteorological visualization system. Contributions welcome for:
- Additional forecast products
- Enhanced visualization techniques
- Performance optimizations
- Bug fixes
- Documentation improvements

## 📜 License

See LICENSE file for details.

## 🙏 Acknowledgments

- National Weather Service for forecast product standards
- Storm Prediction Center for convective outlook methodology
- MetPy project for meteorological calculations
- Streamlit for the excellent web framework

## 📧 Contact

For questions, issues, or suggestions, please open a GitHub issue.

---

**Disclaimer**: This is a demonstration/educational system using simulated data. For actual severe weather forecasts, always consult official meteorological services like the Bureau of Meteorology (Australia) or National Weather Service (USA).
