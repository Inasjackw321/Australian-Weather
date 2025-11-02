"""
Advanced Storm Cell Tracking and Nowcasting System
Tracks individual thunderstorm cells and predicts their evolution
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from datetime import datetime, timedelta
from dataclasses import dataclass
from scipy.spatial.distance import cdist

@dataclass
class StormTrack:
    """Represents a tracked storm cell over time"""
    track_id: int
    positions: List[Tuple[float, float]]  # (lat, lon) pairs
    times: List[datetime]
    intensities: List[float]
    cell_data: List[Dict]
    is_active: bool = True

class StormTracker:
    """Tracks storm cells across multiple time steps"""

    def __init__(self, max_distance: float = 0.5):
        """
        Args:
            max_distance: Maximum distance (degrees) to associate cells between frames
        """
        self.max_distance = max_distance
        self.tracks: List[StormTrack] = []
        self.next_track_id = 1

    def update(self, storm_cells: List[Dict], current_time: datetime) -> List[StormTrack]:
        """
        Update tracks with new storm cell observations
        """
        if not storm_cells:
            # Mark all tracks as inactive
            for track in self.tracks:
                track.is_active = False
            return self.tracks

        # Get current positions
        current_positions = np.array([
            [cell['lat'], cell['lon']] for cell in storm_cells
        ])

        # Get positions of active tracks
        active_tracks = [t for t in self.tracks if t.is_active]

        if not active_tracks:
            # Initialize new tracks for all cells
            for cell in storm_cells:
                self._create_new_track(cell, current_time)
        else:
            # Get last positions of active tracks
            track_positions = np.array([
                track.positions[-1] for track in active_tracks
            ])

            # Calculate distance matrix
            distances = cdist(track_positions, current_positions)

            # Associate cells with tracks (Hungarian algorithm simplified)
            matched_tracks = set()
            matched_cells = set()

            # Greedy matching (closest pairs first)
            while True:
                min_dist = distances.min()
                if min_dist > self.max_distance:
                    break

                track_idx, cell_idx = np.unravel_index(
                    distances.argmin(), distances.shape
                )

                if track_idx not in matched_tracks and cell_idx not in matched_cells:
                    # Update track
                    track = active_tracks[track_idx]
                    cell = storm_cells[cell_idx]

                    track.positions.append((cell['lat'], cell['lon']))
                    track.times.append(current_time)
                    track.intensities.append(cell['intensity'])
                    track.cell_data.append(cell)

                    matched_tracks.add(track_idx)
                    matched_cells.add(cell_idx)

                # Set this cell as matched (infinite distance)
                distances[track_idx, cell_idx] = np.inf

                if len(matched_tracks) == len(active_tracks) or \
                   len(matched_cells) == len(storm_cells):
                    break

            # Create new tracks for unmatched cells
            for cell_idx, cell in enumerate(storm_cells):
                if cell_idx not in matched_cells:
                    self._create_new_track(cell, current_time)

            # Mark unmatched tracks as inactive
            for track_idx, track in enumerate(active_tracks):
                if track_idx not in matched_tracks:
                    track.is_active = False

        return self.tracks

    def _create_new_track(self, cell: Dict, current_time: datetime):
        """Create a new storm track"""
        track = StormTrack(
            track_id=self.next_track_id,
            positions=[(cell['lat'], cell['lon'])],
            times=[current_time],
            intensities=[cell['intensity']],
            cell_data=[cell],
            is_active=True
        )
        self.tracks.append(track)
        self.next_track_id += 1

    def get_active_tracks(self) -> List[StormTrack]:
        """Get currently active tracks"""
        return [t for t in self.tracks if t.is_active]

    def predict_position(self, track: StormTrack,
                        minutes_ahead: int = 30) -> Optional[Tuple[float, float]]:
        """
        Predict future position of a storm cell
        """
        if len(track.positions) < 2:
            return None

        # Calculate velocity from last two positions
        lat1, lon1 = track.positions[-2]
        lat2, lon2 = track.positions[-1]

        time_delta = (track.times[-1] - track.times[-2]).total_seconds() / 60  # minutes

        if time_delta == 0:
            return None

        # Velocity in degrees per minute
        dlat = (lat2 - lat1) / time_delta
        dlon = (lon2 - lon1) / time_delta

        # Predict position
        pred_lat = lat2 + dlat * minutes_ahead
        pred_lon = lon2 + dlon * minutes_ahead

        return (pred_lat, pred_lon)

    def get_storm_motion(self, track: StormTrack) -> Optional[Dict]:
        """
        Calculate storm motion (speed and direction)
        """
        if len(track.positions) < 2:
            return None

        lat1, lon1 = track.positions[-2]
        lat2, lon2 = track.positions[-1]

        time_delta = (track.times[-1] - track.times[-2]).total_seconds() / 3600  # hours

        if time_delta == 0:
            return None

        # Calculate distance (simplified, assumes small distances)
        dlat = lat2 - lat1
        dlon = lon2 - lon1

        # Convert to km (approximate)
        dist_km = np.sqrt((dlat * 111)**2 + (dlon * 111 * np.cos(np.radians(lat1)))**2)
        speed_kmh = dist_km / time_delta

        # Calculate direction
        direction = np.degrees(np.arctan2(dlon, dlat)) % 360

        return {
            'speed_kmh': speed_kmh,
            'direction_deg': direction,
            'velocity_lat': dlat / time_delta,
            'velocity_lon': dlon / time_delta
        }


class NowcastEngine:
    """Generates short-term (0-2 hour) severe weather forecasts"""

    def __init__(self):
        self.tracker = StormTracker()

    def generate_nowcast(self, storm_cells: List[Dict],
                        current_time: datetime,
                        indices: Dict) -> Dict:
        """
        Generate comprehensive nowcast
        """
        # Update storm tracks
        tracks = self.tracker.update(storm_cells, current_time)
        active_tracks = self.tracker.get_active_tracks()

        # Generate predictions for each active storm
        predictions = []
        for track in active_tracks:
            pred = self._predict_storm_evolution(track, indices)
            if pred:
                predictions.append(pred)

        # Identify highest threats
        threat_cells = self._identify_threat_cells(predictions)

        # Generate warning recommendations
        warnings = self._generate_warning_recommendations(predictions, indices)

        # Create impact timeline
        timeline = self._create_impact_timeline(predictions)

        return {
            'current_time': current_time,
            'active_storms': len(active_tracks),
            'total_tracks': len(tracks),
            'predictions': predictions,
            'threat_cells': threat_cells,
            'warnings': warnings,
            'impact_timeline': timeline
        }

    def _predict_storm_evolution(self, track: StormTrack,
                                 indices: Dict) -> Optional[Dict]:
        """
        Predict how a storm cell will evolve
        """
        if not track.is_active or len(track.positions) < 1:
            return None

        current_cell = track.cell_data[-1]
        current_lat, current_lon = track.positions[-1]

        # Get environmental parameters at storm location
        # (simplified - would need interpolation in real system)
        grid_y = int((current_lat + 44) / 34 * 100)
        grid_x = int((current_lon - 113) / 41 * 100)

        grid_y = np.clip(grid_y, 0, 99)
        grid_x = np.clip(grid_x, 0, 99)

        # Extract environmental conditions
        env_stp = indices['stp'][grid_y, grid_x]
        env_scp = indices['scp'][grid_y, grid_x]
        env_hail = indices['hail'][grid_y, grid_x]

        # Predict intensity trend
        intensity_trend = self._predict_intensity_trend(
            track, env_stp, env_scp
        )

        # Predict positions
        positions_15min = self.tracker.predict_position(track, 15)
        positions_30min = self.tracker.predict_position(track, 30)
        positions_60min = self.tracker.predict_position(track, 60)

        # Get motion
        motion = self.tracker.get_storm_motion(track)

        # Assess hazards
        hazards = self._assess_cell_hazards(
            current_cell, env_stp, env_scp, env_hail, intensity_trend
        )

        return {
            'track_id': track.track_id,
            'current_position': (current_lat, current_lon),
            'predicted_15min': positions_15min,
            'predicted_30min': positions_30min,
            'predicted_60min': positions_60min,
            'motion': motion,
            'current_intensity': current_cell['intensity'],
            'intensity_trend': intensity_trend,
            'cell_type': current_cell['type'],
            'hazards': hazards,
            'warning_recommended': hazards['max_threat_level'] >= 3
        }

    def _predict_intensity_trend(self, track: StormTrack,
                                 stp: float, scp: float) -> str:
        """
        Predict if storm will intensify, maintain, or weaken
        """
        if len(track.intensities) < 2:
            # Use environmental conditions
            if scp > 2 or stp > 2:
                return "Intensifying"
            elif scp > 0.5:
                return "Maintaining"
            else:
                return "Weakening"

        # Check recent trend
        recent_trend = track.intensities[-1] - track.intensities[-2]

        # Combine with environment
        if recent_trend > 0.1 and scp > 1:
            return "Rapidly Intensifying"
        elif recent_trend > 0 or scp > 1.5:
            return "Intensifying"
        elif abs(recent_trend) < 0.05 and scp > 0.5:
            return "Maintaining"
        else:
            return "Weakening"

    def _assess_cell_hazards(self, cell: Dict, stp: float,
                            scp: float, hail_param: float,
                            trend: str) -> Dict:
        """
        Assess specific hazards for a storm cell
        """
        hazards = {
            'tornado': {
                'probability': min(cell['tornado_prob'], stp * 0.15),
                'threat_level': 0
            },
            'hail': {
                'max_size': cell['hail_size'],
                'threat_level': 0
            },
            'wind': {
                'max_gust': cell['wind_gust'],
                'threat_level': 0
            }
        }

        # Assess tornado threat
        if hazards['tornado']['probability'] > 0.10:
            hazards['tornado']['threat_level'] = 4  # High
        elif hazards['tornado']['probability'] > 0.05:
            hazards['tornado']['threat_level'] = 3  # Moderate
        elif hazards['tornado']['probability'] > 0.02:
            hazards['tornado']['threat_level'] = 2  # Low

        # Assess hail threat
        if hazards['hail']['max_size'] > 2:
            hazards['hail']['threat_level'] = 4  # Very large hail
        elif hazards['hail']['max_size'] > 1.5:
            hazards['hail']['threat_level'] = 3
        elif hazards['hail']['max_size'] > 1:
            hazards['hail']['threat_level'] = 2
        elif hazards['hail']['max_size'] > 0.5:
            hazards['hail']['threat_level'] = 1

        # Assess wind threat
        if hazards['wind']['max_gust'] > 75:
            hazards['wind']['threat_level'] = 4  # Destructive
        elif hazards['wind']['max_gust'] > 65:
            hazards['wind']['threat_level'] = 3
        elif hazards['wind']['max_gust'] > 58:
            hazards['wind']['threat_level'] = 2
        elif hazards['wind']['max_gust'] > 40:
            hazards['wind']['threat_level'] = 1

        # Enhancement for intensifying storms
        if trend in ["Intensifying", "Rapidly Intensifying"]:
            for hazard in hazards.values():
                if isinstance(hazard, dict) and 'threat_level' in hazard:
                    hazard['threat_level'] = min(4, hazard['threat_level'] + 1)

        hazards['max_threat_level'] = max([
            h['threat_level'] for h in hazards.values()
            if isinstance(h, dict) and 'threat_level' in h
        ])

        return hazards

    def _identify_threat_cells(self, predictions: List[Dict]) -> List[Dict]:
        """
        Identify the highest threat storm cells
        """
        threat_cells = [
            p for p in predictions
            if p and p.get('warning_recommended', False)
        ]

        # Sort by threat level
        threat_cells.sort(
            key=lambda x: x['hazards']['max_threat_level'],
            reverse=True
        )

        return threat_cells[:5]  # Top 5 threats

    def _generate_warning_recommendations(self, predictions: List[Dict],
                                         indices: Dict) -> List[Dict]:
        """
        Generate warning recommendations
        """
        warnings = []

        for pred in predictions:
            if not pred or not pred.get('warning_recommended'):
                continue

            hazards = pred['hazards']
            warning_type = None
            warning_level = "Warning"

            # Determine warning type
            if hazards['tornado']['threat_level'] >= 3:
                warning_type = "Tornado"
                if hazards['tornado']['threat_level'] >= 4:
                    warning_level = "Tornado Emergency"
            elif hazards['max_threat_level'] >= 3:
                warning_type = "Severe Thunderstorm"

            if warning_type:
                warnings.append({
                    'track_id': pred['track_id'],
                    'type': warning_type,
                    'level': warning_level,
                    'position': pred['current_position'],
                    'motion': pred['motion'],
                    'hazards': {
                        'tornado': hazards['tornado']['probability'] > 0.05,
                        'hail': hazards['hail']['max_size'],
                        'wind': hazards['wind']['max_gust']
                    },
                    'predicted_path': [
                        pred['predicted_15min'],
                        pred['predicted_30min'],
                        pred['predicted_60min']
                    ]
                })

        return warnings

    def _create_impact_timeline(self, predictions: List[Dict]) -> List[Dict]:
        """
        Create timeline of when/where impacts expected
        """
        timeline = []

        for pred in predictions:
            if not pred:
                continue

            for minutes, pos_key in [(15, 'predicted_15min'),
                                    (30, 'predicted_30min'),
                                    (60, 'predicted_60min')]:
                if pred[pos_key]:
                    timeline.append({
                        'time_offset_minutes': minutes,
                        'track_id': pred['track_id'],
                        'position': pred[pos_key],
                        'intensity': pred['current_intensity'],
                        'hazard_level': pred['hazards']['max_threat_level']
                    })

        # Sort by time
        timeline.sort(key=lambda x: x['time_offset_minutes'])

        return timeline
