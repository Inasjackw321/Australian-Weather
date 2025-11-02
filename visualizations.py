"""
Advanced Weather Visualization System
Creates NWS-style graphics for thunderstorm forecasting
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap, BoundaryNorm
from matplotlib.patches import Circle, Polygon
import plotly.graph_objects as go
import plotly.express as px
from typing import Dict, List, Tuple, Optional
from datetime import datetime
from risk_assessment import RiskAssessment

class WeatherVisualizations:
    """Professional weather visualization tools"""

    # Color schemes matching NWS/SPC standards
    SPC_COLORS = {
        0: '#C0C0C0',  # No Risk
        1: '#76D945',  # General Thunder
        2: '#66A366',  # Marginal
        3: '#FFFF00',  # Slight
        4: '#FF9900',  # Enhanced
        5: '#FF0000',  # Moderate
        6: '#FF00FF',  # High
    }

    RADAR_COLORS = [
        '#FFFFFF', '#00FFFF', '#0099FF', '#0000FF',
        '#00FF00', '#00BB00', '#007700',
        '#FFFF00', '#FFBB00', '#FF7700',
        '#FF0000', '#BB0000', '#770000',
        '#FF00FF', '#BB00BB'
    ]

    CAPE_COLORS = ['#FFFFFF', '#E0E0FF', '#C0C0FF', '#9090FF',
                   '#6060FF', '#3030FF', '#0000FF',
                   '#00FF00', '#FFFF00', '#FFAA00', '#FF0000']

    @staticmethod
    def create_convective_outlook_map(outlook: Dict,
                                     hazard: str = 'any_severe') -> go.Figure:
        """
        Create SPC-style convective outlook map
        """
        lats = outlook['categorical_risks'][hazard]
        lons_grid = np.linspace(113, 154, lats.shape[1])
        lats_grid = np.linspace(-44, -10, lats.shape[0])

        # Create custom colorscale
        colorscale = []
        for level, color in WeatherVisualizations.SPC_COLORS.items():
            if level <= 6:
                colorscale.append([level / 6, color])

        fig = go.Figure()

        # Add risk areas as contours
        for level in range(2, 7):  # Start from Marginal
            mask = (lats >= level).astype(int)
            if mask.sum() > 0:
                fig.add_trace(go.Contour(
                    x=lons_grid,
                    y=lats_grid,
                    z=mask,
                    contours=dict(
                        start=0.5,
                        end=1.5,
                        size=1,
                        coloring='none'
                    ),
                    line=dict(
                        color=WeatherVisualizations.SPC_COLORS[level],
                        width=3
                    ),
                    showscale=False,
                    name=RiskAssessment.RISK_CATEGORIES[level]['name'],
                    hoverinfo='name'
                ))

        # Add filled contours for the base layer
        fig.add_trace(go.Contour(
            x=lons_grid,
            y=lats_grid,
            z=lats,
            colorscale=colorscale,
            contours=dict(
                start=0,
                end=6,
                size=1
            ),
            opacity=0.4,
            showscale=True,
            colorbar=dict(
                title="Risk Level",
                tickvals=[0, 1, 2, 3, 4, 5, 6],
                ticktext=['None', 'General', 'Marginal', 'Slight',
                         'Enhanced', 'Moderate', 'High']
            )
        ))

        fig.update_layout(
            title=f"Convective Outlook - {hazard.replace('_', ' ').title()}<br>" +
                  f"Valid: {outlook['valid_time'].strftime('%Y-%m-%d %H:%M UTC')}",
            xaxis_title="Longitude",
            yaxis_title="Latitude",
            height=700,
            width=900,
            font=dict(size=12),
            plot_bgcolor='#F0F0F0',
            paper_bgcolor='white'
        )

        fig.update_xaxes(showgrid=True, gridwidth=1, gridcolor='lightgray')
        fig.update_yaxes(showgrid=True, gridwidth=1, gridcolor='lightgray')

        return fig

    @staticmethod
    def create_probability_map(probabilities: Dict,
                              hazard: str,
                              lons: np.ndarray,
                              lats: np.ndarray) -> go.Figure:
        """
        Create probabilistic forecast map
        """
        prob = probabilities[hazard] * 100  # Convert to percentage

        fig = go.Figure()

        # Probability contours
        levels = [2, 5, 10, 15, 30, 45, 60]
        colors = ['#76D945', '#66A366', '#FFFF00', '#FF9900',
                 '#FF0000', '#BB0000', '#FF00FF']

        for i, level in enumerate(levels):
            mask = (prob >= level).astype(float)
            if mask.sum() > 0:
                fig.add_trace(go.Contour(
                    x=lons[0, :],
                    y=lats[:, 0],
                    z=mask,
                    contours=dict(
                        start=0.5,
                        end=1.5,
                        size=1,
                        coloring='none'
                    ),
                    line=dict(color=colors[i], width=2),
                    showscale=False,
                    name=f'{level}%',
                    hoverinfo='name'
                ))

        # Add filled probability map
        fig.add_trace(go.Heatmap(
            x=lons[0, :],
            y=lats[:, 0],
            z=prob,
            colorscale='YlOrRd',
            opacity=0.5,
            showscale=True,
            colorbar=dict(
                title="Probability (%)",
                ticksuffix="%"
            ),
            hovertemplate='Lat: %{y:.2f}<br>Lon: %{x:.2f}<br>Probability: %{z:.1f}%<extra></extra>'
        ))

        fig.update_layout(
            title=f"{hazard.replace('_', ' ').title()} Probability",
            xaxis_title="Longitude",
            yaxis_title="Latitude",
            height=700,
            width=900,
            font=dict(size=12)
        )

        return fig

    @staticmethod
    def create_parameter_map(data: Dict, parameter: str,
                           title: str = None) -> go.Figure:
        """
        Create contoured parameter map (CAPE, shear, etc.)
        """
        lons = data['lons']
        lats = data['lats']
        values = data[parameter]

        if title is None:
            title = parameter.upper()

        # Parameter-specific settings
        param_config = {
            'cape': {
                'colorscale': 'Jet',
                'unit': 'J/kg',
                'contour_levels': [500, 1000, 1500, 2000, 2500, 3000, 4000]
            },
            'shear': {
                'colorscale': 'Viridis',
                'unit': 'kt',
                'contour_levels': [20, 30, 40, 50, 60]
            },
            'helicity': {
                'colorscale': 'Plasma',
                'unit': 'm²/s²',
                'contour_levels': [100, 150, 200, 300, 400]
            },
            'dewpoint': {
                'colorscale': 'Blues',
                'unit': '°C',
                'contour_levels': [15, 18, 20, 22, 24]
            },
            'temperature': {
                'colorscale': 'RdYlBu_r',
                'unit': '°C',
                'contour_levels': [20, 25, 30, 35, 40]
            }
        }

        config = param_config.get(parameter, {
            'colorscale': 'Viridis',
            'unit': '',
            'contour_levels': []
        })

        fig = go.Figure()

        # Add filled contours
        fig.add_trace(go.Contour(
            x=lons[0, :],
            y=lats[:, 0],
            z=values,
            colorscale=config['colorscale'],
            contours=dict(
                coloring='heatmap',
                showlabels=True,
                labelfont=dict(size=10, color='white')
            ),
            colorbar=dict(
                title=config['unit'],
                ticksuffix=' ' + config['unit']
            ),
            hovertemplate='Lat: %{y:.2f}<br>Lon: %{x:.2f}<br>Value: %{z:.0f}<extra></extra>'
        ))

        # Add specific contour lines
        if config['contour_levels']:
            for level in config['contour_levels']:
                mask = (values >= level).astype(float)
                if mask.sum() > 0:
                    fig.add_trace(go.Contour(
                        x=lons[0, :],
                        y=lats[:, 0],
                        z=mask,
                        contours=dict(
                            start=0.5,
                            end=1.5,
                            size=1,
                            coloring='none'
                        ),
                        line=dict(color='black', width=1.5),
                        showscale=False,
                        name=f'{level} {config["unit"]}',
                        hoverinfo='name'
                    ))

        fig.update_layout(
            title=title,
            xaxis_title="Longitude",
            yaxis_title="Latitude",
            height=700,
            width=900,
            font=dict(size=12)
        )

        return fig

    @staticmethod
    def create_composite_index_map(indices: Dict,
                                  index_name: str,
                                  lons: np.ndarray,
                                  lats: np.ndarray) -> go.Figure:
        """
        Create map for composite indices (STP, SCP, etc.)
        """
        values = indices[index_name]

        # Index-specific configurations
        configs = {
            'stp': {
                'title': 'Significant Tornado Parameter',
                'levels': [0.5, 1, 2, 4, 6],
                'colorscale': 'Reds'
            },
            'scp': {
                'title': 'Supercell Composite Parameter',
                'levels': [0.5, 1, 2, 4, 8],
                'colorscale': 'YlOrRd'
            },
            'ehi': {
                'title': 'Energy-Helicity Index',
                'levels': [0.5, 1, 2, 3, 5],
                'colorscale': 'Purples'
            },
            'hail': {
                'title': 'Significant Hail Parameter',
                'levels': [0.5, 1, 2, 3, 4],
                'colorscale': 'Blues'
            }
        }

        config = configs.get(index_name, {
            'title': index_name.upper(),
            'levels': [],
            'colorscale': 'Viridis'
        })

        fig = go.Figure()

        # Base heatmap
        fig.add_trace(go.Heatmap(
            x=lons[0, :],
            y=lats[:, 0],
            z=values,
            colorscale=config['colorscale'],
            opacity=0.7,
            showscale=True,
            colorbar=dict(title=config['title'])
        ))

        # Contour lines
        for level in config['levels']:
            mask = (values >= level).astype(float)
            if mask.sum() > 0:
                fig.add_trace(go.Contour(
                    x=lons[0, :],
                    y=lats[:, 0],
                    z=mask,
                    contours=dict(
                        start=0.5,
                        end=1.5,
                        size=1,
                        coloring='none'
                    ),
                    line=dict(color='black', width=2),
                    showscale=False,
                    name=f'{level}',
                    hoverinfo='name'
                ))

        fig.update_layout(
            title=config['title'],
            xaxis_title="Longitude",
            yaxis_title="Latitude",
            height=700,
            width=900
        )

        return fig

    @staticmethod
    def create_storm_cell_map(storm_cells: List[Dict],
                             lons: np.ndarray,
                             lats: np.ndarray,
                             tracks: List = None) -> go.Figure:
        """
        Create radar-style map with storm cells
        """
        fig = go.Figure()

        # Add base map grid
        fig.add_trace(go.Scatter(
            x=lons[0, :],
            y=lats[:, 0],
            mode='markers',
            marker=dict(size=1, color='lightgray'),
            showlegend=False,
            hoverinfo='skip'
        ))

        if storm_cells:
            # Separate cells by type
            cell_types = {}
            for cell in storm_cells:
                cell_type = cell['type']
                if cell_type not in cell_types:
                    cell_types[cell_type] = {'lats': [], 'lons': [],
                                             'sizes': [], 'text': []}

                cell_types[cell_type]['lats'].append(cell['lat'])
                cell_types[cell_type]['lons'].append(cell['lon'])
                cell_types[cell_type]['sizes'].append(cell['max_dbz'])

                hover_text = (
                    f"Type: {cell['type']}<br>"
                    f"Intensity: {cell['intensity']:.2f}<br>"
                    f"Max dBZ: {cell['max_dbz']:.1f}<br>"
                    f"CAPE: {cell['cape']:.0f} J/kg<br>"
                    f"Shear: {cell['shear']:.0f} kt<br>"
                    f"Hail: {cell['hail_size']:.1f} in<br>"
                    f"Wind: {cell['wind_gust']:.0f} mph"
                )
                if cell['tornado_prob'] > 0:
                    hover_text += f"<br>Tornado Prob: {cell['tornado_prob']:.1%}"

                cell_types[cell_type]['text'].append(hover_text)

            # Plot cells by type with different colors
            type_colors = {
                'Supercell': '#FF00FF',
                'Severe': '#FF0000',
                'Ordinary': '#FFFF00',
                'Weak': '#00FF00'
            }

            for cell_type, data in cell_types.items():
                fig.add_trace(go.Scatter(
                    x=data['lons'],
                    y=data['lats'],
                    mode='markers',
                    name=cell_type,
                    marker=dict(
                        size=[s/2 for s in data['sizes']],
                        color=type_colors.get(cell_type, '#888888'),
                        symbol='circle',
                        line=dict(color='black', width=2)
                    ),
                    text=data['text'],
                    hovertemplate='%{text}<extra></extra>'
                ))

        # Add storm tracks if provided
        if tracks:
            for track in tracks:
                if not track.is_active or len(track.positions) < 2:
                    continue

                lats_track = [pos[0] for pos in track.positions]
                lons_track = [pos[1] for pos in track.positions]

                fig.add_trace(go.Scatter(
                    x=lons_track,
                    y=lats_track,
                    mode='lines+markers',
                    name=f'Track {track.track_id}',
                    line=dict(color='black', width=2, dash='dash'),
                    marker=dict(size=4, color='black'),
                    showlegend=True
                ))

        fig.update_layout(
            title="Storm Cell Analysis",
            xaxis_title="Longitude",
            yaxis_title="Latitude",
            height=800,
            width=1000,
            plot_bgcolor='#E8E8E8',
            showlegend=True
        )

        return fig

    @staticmethod
    def create_hodograph(u_winds: np.ndarray, v_winds: np.ndarray,
                        heights: np.ndarray) -> go.Figure:
        """
        Create hodograph for wind profile visualization
        """
        fig = go.Figure()

        # Plot wind vectors
        fig.add_trace(go.Scatter(
            x=u_winds,
            y=v_winds,
            mode='lines+markers',
            line=dict(color='blue', width=2),
            marker=dict(size=8, color=heights, colorscale='Viridis',
                       showscale=True, colorbar=dict(title='Height (km)')),
            text=[f'{h:.1f} km' for h in heights],
            hovertemplate='U: %{x:.1f} kt<br>V: %{y:.1f} kt<br>Height: %{text}<extra></extra>'
        ))

        # Add range rings
        for speed in [20, 40, 60, 80]:
            theta = np.linspace(0, 2*np.pi, 100)
            x_ring = speed * np.cos(theta)
            y_ring = speed * np.sin(theta)

            fig.add_trace(go.Scatter(
                x=x_ring,
                y=y_ring,
                mode='lines',
                line=dict(color='lightgray', dash='dash'),
                showlegend=False,
                hoverinfo='skip'
            ))

        fig.update_layout(
            title="Wind Hodograph",
            xaxis_title="U Component (kt)",
            yaxis_title="V Component (kt)",
            height=600,
            width=600,
            xaxis=dict(zeroline=True, zerolinewidth=2, zerolinecolor='black'),
            yaxis=dict(zeroline=True, zerolinewidth=2, zerolinecolor='black',
                      scaleanchor='x', scaleratio=1)
        )

        return fig

    @staticmethod
    def create_multi_parameter_dashboard(data: Dict, indices: Dict) -> List[go.Figure]:
        """
        Create a comprehensive multi-panel dashboard
        """
        figs = []

        # 1. CAPE analysis
        figs.append(WeatherVisualizations.create_parameter_map(
            data, 'cape', 'Convective Available Potential Energy (CAPE)'
        ))

        # 2. Wind Shear
        figs.append(WeatherVisualizations.create_parameter_map(
            data, 'shear', '0-6 km Bulk Wind Shear'
        ))

        # 3. STP
        figs.append(WeatherVisualizations.create_composite_index_map(
            indices, 'stp', data['lons'], data['lats']
        ))

        # 4. SCP
        figs.append(WeatherVisualizations.create_composite_index_map(
            indices, 'scp', data['lons'], data['lats']
        ))

        # 5. Storm cells
        figs.append(WeatherVisualizations.create_storm_cell_map(
            data['storm_cells'], data['lons'], data['lats']
        ))

        return figs
