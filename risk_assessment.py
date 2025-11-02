"""
SPC-Style Risk Assessment Engine
Implements categorical and probabilistic severe weather outlooks
"""

import numpy as np
from typing import Dict, List, Tuple
from scipy.ndimage import gaussian_filter, label
from datetime import datetime

class RiskAssessment:
    """Storm Prediction Center style risk assessment"""

    # Risk categories (SPC style)
    RISK_CATEGORIES = {
        0: {'name': 'No Risk', 'color': '#C0C0C0', 'threshold': 0},
        1: {'name': 'General Thunder', 'color': '#76D945', 'threshold': 0.02},
        2: {'name': 'Marginal', 'color': '#66A366', 'threshold': 0.05},
        3: {'name': 'Slight', 'color': '#FFFF00', 'threshold': 0.15},
        4: {'name': 'Enhanced', 'color': '#FF9900', 'threshold': 0.30},
        5: {'name': 'Moderate', 'color': '#FF0000', 'threshold': 0.45},
        6: {'name': 'High', 'color': '#FF00FF', 'threshold': 0.60}
    }

    # Hazard types
    HAZARD_TYPES = ['tornado', 'wind', 'hail', 'any_severe']

    @staticmethod
    def calculate_severe_probability(indices: Dict) -> Dict[str, np.ndarray]:
        """
        Calculate probabilistic forecasts for severe weather hazards
        Returns probability maps (0-1 scale)
        """
        stp = indices['stp']
        scp = indices['scp']
        ehi = indices['ehi']
        hail_param = indices['hail']
        wind_param = indices['wind']
        derecho = indices['derecho']

        # Tornado probability (based on STP and EHI)
        tornado_prob = np.clip(
            0.02 * stp**2 + 0.03 * ehi**1.5,
            0, 0.95
        )
        tornado_prob = gaussian_filter(tornado_prob, sigma=2)

        # Severe wind probability (based on wind parameter and derecho index)
        wind_prob = np.clip(
            0.05 * wind_param**1.5 + 0.08 * derecho**1.3,
            0, 0.95
        )
        wind_prob = gaussian_filter(wind_prob, sigma=2)

        # Significant hail probability
        hail_prob = np.clip(
            0.04 * hail_param**1.5 + 0.02 * scp,
            0, 0.95
        )
        hail_prob = gaussian_filter(hail_prob, sigma=2)

        # Any severe probability (maximum of individual hazards)
        any_severe = np.maximum.reduce([tornado_prob, wind_prob, hail_prob])
        any_severe = gaussian_filter(any_severe, sigma=1.5)

        return {
            'tornado': tornado_prob,
            'wind': wind_prob,
            'hail': hail_prob,
            'any_severe': any_severe
        }

    @staticmethod
    def categorize_risk(probability: np.ndarray) -> np.ndarray:
        """
        Convert probability to categorical risk
        Returns integer array with risk category codes
        """
        risk_map = np.zeros_like(probability, dtype=int)

        for level, info in sorted(RiskAssessment.RISK_CATEGORIES.items(),
                                 key=lambda x: x[0], reverse=True):
            risk_map = np.where(
                probability >= info['threshold'],
                level,
                risk_map
            )

        return risk_map

    @staticmethod
    def generate_convective_outlook(data: Dict, indices: Dict,
                                   outlook_day: int = 1) -> Dict:
        """
        Generate complete convective outlook similar to SPC
        """
        # Calculate probabilities
        probabilities = RiskAssessment.calculate_severe_probability(indices)

        # Categorize risks
        categorical_risks = {}
        for hazard, prob in probabilities.items():
            categorical_risks[hazard] = RiskAssessment.categorize_risk(prob)

        # Calculate coverage (percentage of area under risk)
        total_points = categorical_risks['any_severe'].size
        coverage = {}
        for hazard, risk_map in categorical_risks.items():
            coverage[hazard] = {}
            for level, info in RiskAssessment.RISK_CATEGORIES.items():
                count = np.sum(risk_map >= level)
                coverage[hazard][info['name']] = (count / total_points) * 100

        # Identify risk areas
        risk_areas = RiskAssessment.identify_risk_areas(
            categorical_risks['any_severe'],
            data['lats'],
            data['lons']
        )

        # Generate text summary
        summary = RiskAssessment.generate_outlook_summary(
            categorical_risks,
            probabilities,
            coverage,
            risk_areas,
            outlook_day
        )

        return {
            'outlook_day': outlook_day,
            'valid_time': data['valid_time'],
            'probabilities': probabilities,
            'categorical_risks': categorical_risks,
            'coverage': coverage,
            'risk_areas': risk_areas,
            'summary': summary,
            'max_risk_level': int(np.max(categorical_risks['any_severe']))
        }

    @staticmethod
    def identify_risk_areas(risk_map: np.ndarray, lats: np.ndarray,
                          lons: np.ndarray) -> List[Dict]:
        """
        Identify and characterize discrete risk areas
        """
        areas = []

        # Find connected regions for each risk level (3 and above)
        for level in range(3, 7):
            binary_map = (risk_map >= level).astype(int)
            labeled, num_features = label(binary_map)

            for region_id in range(1, num_features + 1):
                region_mask = (labeled == region_id)

                # Skip small regions
                if np.sum(region_mask) < 20:
                    continue

                # Calculate region properties
                region_lats = lats[region_mask]
                region_lons = lons[region_mask]

                center_lat = np.mean(region_lats)
                center_lon = np.mean(region_lons)

                min_lat, max_lat = np.min(region_lats), np.max(region_lats)
                min_lon, max_lon = np.min(region_lons), np.max(region_lons)

                areas.append({
                    'level': level,
                    'level_name': RiskAssessment.RISK_CATEGORIES[level]['name'],
                    'center_lat': float(center_lat),
                    'center_lon': float(center_lon),
                    'bounds': {
                        'min_lat': float(min_lat),
                        'max_lat': float(max_lat),
                        'min_lon': float(min_lon),
                        'max_lon': float(max_lon)
                    },
                    'area_points': int(np.sum(region_mask))
                })

        # Sort by risk level (highest first)
        areas.sort(key=lambda x: x['level'], reverse=True)

        return areas

    @staticmethod
    def generate_outlook_summary(categorical_risks: Dict,
                                probabilities: Dict,
                                coverage: Dict,
                                risk_areas: List[Dict],
                                outlook_day: int) -> str:
        """
        Generate text summary of the convective outlook
        """
        max_risk = max([np.max(risk) for risk in categorical_risks.values()])
        max_risk_name = RiskAssessment.RISK_CATEGORIES[max_risk]['name']

        # Get maximum probabilities
        max_tornado_prob = int(np.max(probabilities['tornado']) * 100)
        max_wind_prob = int(np.max(probabilities['wind']) * 100)
        max_hail_prob = int(np.max(probabilities['hail']) * 100)

        summary = f"""
DAY {outlook_day} CONVECTIVE OUTLOOK
NWS AUSTRALIA SEVERE THUNDERSTORM PREDICTION
VALID TIME: {datetime.now().strftime('%Y-%m-%d %H:%M UTC')}

...SUMMARY...
Maximum Risk Level: {max_risk_name.upper()}

Severe thunderstorms are expected across portions of the outlook area.
The greatest severe weather threat exists where {max_risk_name} risk is indicated.

...HAZARDS OVERVIEW...
• Tornado Risk: Up to {max_tornado_prob}% probability
• Severe Wind Risk: Up to {max_wind_prob}% probability
• Large Hail Risk: Up to {max_hail_prob}% probability

...AFFECTED REGIONS...
"""

        # Add risk area details
        if risk_areas:
            for i, area in enumerate(risk_areas[:3], 1):  # Top 3 areas
                summary += f"\n{i}. {area['level_name'].upper()} RISK AREA\n"
                summary += f"   Center: {area['center_lat']:.1f}°, {area['center_lon']:.1f}°\n"
                summary += f"   Coverage: {area['area_points']} grid points\n"
        else:
            summary += "\nNo significant risk areas identified.\n"

        summary += "\n...METEOROLOGICAL DISCUSSION...\n"

        # Add automated discussion based on conditions
        if max_risk >= 5:
            summary += """
A potentially dangerous severe weather situation is developing. Strong to
violent thunderstorms are expected. Very large hail, destructive winds, and
tornadoes are all possible. Enhanced environmental conditions with high CAPE
and strong wind shear support the development of supercell thunderstorms.
"""
        elif max_risk >= 3:
            summary += """
Severe thunderstorms are likely across the risk area. Environmental conditions
including moderate instability and sufficient wind shear support organized
convection. Damaging winds, large hail, and isolated tornadoes are possible.
"""
        elif max_risk >= 2:
            summary += """
Isolated severe thunderstorms are possible. Marginal environmental conditions
may support brief periods of organized convection. Primary threats include
gusty winds and small hail.
"""
        else:
            summary += """
Thunderstorms may develop, but severe weather is not expected. Environmental
conditions are generally unfavorable for organized severe convection.
"""

        return summary.strip()

    @staticmethod
    def calculate_watch_probability(indices: Dict,
                                   threshold: str = 'severe') -> Dict:
        """
        Calculate probability of watches being issued
        """
        stp = indices['stp']
        scp = indices['scp']
        wind_param = indices['wind']

        if threshold == 'tornado':
            # Tornado watch probability
            watch_prob = np.clip(stp * 0.25, 0, 0.95)
        elif threshold == 'severe':
            # Severe thunderstorm watch probability
            watch_prob = np.clip(
                (scp * 0.15 + wind_param * 0.20) / 2,
                0, 0.95
            )
        else:
            watch_prob = np.zeros_like(stp)

        watch_prob = gaussian_filter(watch_prob, sigma=2)

        return {
            'probability': watch_prob,
            'threshold': threshold,
            'areas_above_40pct': np.sum(watch_prob > 0.4)
        }

    @staticmethod
    def generate_mesoscale_discussion_title(data: Dict, indices: Dict) -> str:
        """
        Generate title for mesoscale discussion
        """
        max_stp = np.max(indices['stp'])
        max_wind = np.max(indices['wind'])
        max_hail = np.max(indices['hail'])

        hazards = []
        if max_stp > 2:
            hazards.append("Tornado")
        if max_hail > 1.5:
            hazards.append("Large Hail")
        if max_wind > 2:
            hazards.append("Damaging Winds")

        if not hazards:
            hazards = ["Thunderstorms"]

        return f"MESOSCALE DISCUSSION: {' / '.join(hazards)}"

    @staticmethod
    def assess_nowcast_threat(storm_cells: List[Dict],
                            indices: Dict) -> Dict:
        """
        Assess immediate (0-2 hour) severe weather threat from current storms
        """
        if not storm_cells:
            return {
                'threat_level': 'None',
                'warned_storms': 0,
                'severe_storms': 0,
                'total_storms': 0
            }

        supercells = [c for c in storm_cells if c['type'] == 'Supercell']
        severe_storms = [c for c in storm_cells
                        if c['type'] in ['Supercell', 'Severe']]

        # Count storms that would warrant warnings
        warned_storms = [
            c for c in storm_cells
            if c['max_dbz'] > 55 or c['vrotation'] > 0.015 or c['hail_size'] > 1
        ]

        threat_level = 'None'
        if len(supercells) >= 3:
            threat_level = 'Extreme'
        elif len(supercells) >= 1:
            threat_level = 'High'
        elif len(severe_storms) >= 3:
            threat_level = 'Moderate'
        elif len(severe_storms) >= 1:
            threat_level = 'Marginal'

        return {
            'threat_level': threat_level,
            'warned_storms': len(warned_storms),
            'severe_storms': len(severe_storms),
            'supercells': len(supercells),
            'total_storms': len(storm_cells),
            'max_rotation': max([c['vrotation'] for c in storm_cells]),
            'max_reflectivity': max([c['max_dbz'] for c in storm_cells]),
            'max_hail': max([c['hail_size'] for c in storm_cells])
        }
