"""
Advanced Weather Data Generator for Thunderstorm Forecasting
Generates realistic atmospheric parameters and weather data
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from scipy.ndimage import gaussian_filter
from typing import Dict, Tuple, List

class WeatherDataGenerator:
    """Generates realistic weather data for thunderstorm forecasting"""

    def __init__(self, grid_size: Tuple[int, int] = (100, 100)):
        self.grid_size = grid_size
        self.lat_range = (-44, -10)  # Australia latitude range
        self.lon_range = (113, 154)  # Australia longitude range

    def generate_coordinate_grid(self) -> Tuple[np.ndarray, np.ndarray]:
        """Generate latitude and longitude grids"""
        lats = np.linspace(self.lat_range[0], self.lat_range[1], self.grid_size[0])
        lons = np.linspace(self.lon_range[0], self.lon_range[1], self.grid_size[1])
        return np.meshgrid(lons, lats)

    def generate_cape_field(self, seed: int = None) -> np.ndarray:
        """
        Generate Convective Available Potential Energy (CAPE) field
        CAPE values in J/kg - indicates atmospheric instability
        """
        if seed is not None:
            np.random.seed(seed)

        # Create base field with multiple scales of variation
        base = np.random.rand(*self.grid_size) * 2000

        # Add mesoscale features (100-1000 km)
        mesoscale = gaussian_filter(np.random.rand(*self.grid_size) * 3000, sigma=10)

        # Add synoptic scale features (>1000 km)
        synoptic = gaussian_filter(np.random.rand(*self.grid_size) * 2500, sigma=20)

        # Combine scales
        cape = base + mesoscale + synoptic

        # Add hotspots for severe weather potential
        num_hotspots = np.random.randint(2, 5)
        for _ in range(num_hotspots):
            center_y = np.random.randint(20, 80)
            center_x = np.random.randint(20, 80)
            y, x = np.ogrid[:self.grid_size[0], :self.grid_size[1]]
            mask = np.exp(-((x - center_x)**2 + (y - center_y)**2) / (15**2))
            cape += mask * np.random.uniform(2000, 4000)

        # Smooth and constrain values
        cape = gaussian_filter(cape, sigma=3)
        cape = np.clip(cape, 0, 6000)

        return cape

    def generate_shear_field(self, seed: int = None) -> np.ndarray:
        """
        Generate wind shear field (0-6km bulk shear)
        Values in knots - critical for supercell development
        """
        if seed is not None:
            np.random.seed(seed + 1)

        # Base shear pattern
        base = np.random.rand(*self.grid_size) * 20

        # Add jet stream influences
        jet = gaussian_filter(np.random.rand(*self.grid_size) * 40, sigma=15)

        # Add frontal boundaries
        frontal = gaussian_filter(np.random.rand(*self.grid_size) * 30, sigma=8)

        shear = base + jet + frontal

        # Add shear maxima
        num_maxima = np.random.randint(1, 4)
        for _ in range(num_maxima):
            center_y = np.random.randint(15, 85)
            center_x = np.random.randint(15, 85)
            y, x = np.ogrid[:self.grid_size[0], :self.grid_size[1]]
            mask = np.exp(-((x - center_x)**2 + (y - center_y)**2) / (12**2))
            shear += mask * np.random.uniform(25, 50)

        shear = gaussian_filter(shear, sigma=2.5)
        shear = np.clip(shear, 0, 80)

        return shear

    def generate_helicity_field(self, seed: int = None) -> np.ndarray:
        """
        Generate Storm Relative Helicity (0-3km SRH)
        Values in m²/s² - indicates tornado potential
        """
        if seed is not None:
            np.random.seed(seed + 2)

        base = np.random.rand(*self.grid_size) * 100
        mesoscale = gaussian_filter(np.random.rand(*self.grid_size) * 200, sigma=12)

        helicity = base + mesoscale

        # Add high helicity corridors
        num_corridors = np.random.randint(1, 3)
        for _ in range(num_corridors):
            center_y = np.random.randint(10, 90)
            center_x = np.random.randint(10, 90)
            y, x = np.ogrid[:self.grid_size[0], :self.grid_size[1]]

            # Create elongated corridor
            angle = np.random.uniform(0, 2 * np.pi)
            rotated_x = (x - center_x) * np.cos(angle) - (y - center_y) * np.sin(angle)
            rotated_y = (x - center_x) * np.sin(angle) + (y - center_y) * np.cos(angle)
            mask = np.exp(-(rotated_x**2 / (30**2) + rotated_y**2 / (8**2)))
            helicity += mask * np.random.uniform(200, 400)

        helicity = gaussian_filter(helicity, sigma=2)
        helicity = np.clip(helicity, 0, 600)

        return helicity

    def generate_lifted_index(self, cape: np.ndarray) -> np.ndarray:
        """
        Generate Lifted Index from CAPE
        Negative values indicate instability
        """
        # Inverse relationship with CAPE
        li = -1 * (cape / 500) + np.random.randn(*self.grid_size) * 2
        li = gaussian_filter(li, sigma=2)
        li = np.clip(li, -12, 6)
        return li

    def generate_dewpoint_field(self, seed: int = None) -> np.ndarray:
        """
        Generate surface dewpoint field
        Values in Celsius - indicates moisture availability
        """
        if seed is not None:
            np.random.seed(seed + 3)

        # Base moisture
        base = np.random.rand(*self.grid_size) * 10 + 10

        # Add moisture plumes
        plumes = gaussian_filter(np.random.rand(*self.grid_size) * 15, sigma=18)

        dewpoint = base + plumes

        # Add moisture axes
        num_axes = np.random.randint(1, 3)
        for _ in range(num_axes):
            center_y = np.random.randint(0, self.grid_size[0])
            center_x = np.random.randint(0, self.grid_size[1])
            y, x = np.ogrid[:self.grid_size[0], :self.grid_size[1]]

            angle = np.random.uniform(0, 2 * np.pi)
            rotated_x = (x - center_x) * np.cos(angle) - (y - center_y) * np.sin(angle)
            rotated_y = (x - center_x) * np.sin(angle) + (y - center_y) * np.cos(angle)
            mask = np.exp(-(rotated_x**2 / (40**2) + rotated_y**2 / (10**2)))
            dewpoint += mask * np.random.uniform(5, 12)

        dewpoint = gaussian_filter(dewpoint, sigma=3)
        dewpoint = np.clip(dewpoint, 5, 28)

        return dewpoint

    def generate_temperature_field(self, dewpoint: np.ndarray, seed: int = None) -> np.ndarray:
        """
        Generate surface temperature field
        Values in Celsius
        """
        if seed is not None:
            np.random.seed(seed + 4)

        # Temperature should be higher than dewpoint
        temp_depression = np.random.rand(*self.grid_size) * 8 + 4
        temperature = dewpoint + temp_depression

        # Add spatial variation
        variation = gaussian_filter(np.random.randn(*self.grid_size) * 3, sigma=5)
        temperature += variation

        temperature = gaussian_filter(temperature, sigma=2)
        temperature = np.clip(temperature, 15, 42)

        return temperature

    def generate_pressure_field(self, seed: int = None) -> np.ndarray:
        """
        Generate mean sea level pressure field
        Values in hPa
        """
        if seed is not None:
            np.random.seed(seed + 5)

        # Base pressure
        base = np.ones(self.grid_size) * 1013

        # Add pressure systems
        systems = gaussian_filter(np.random.randn(*self.grid_size) * 15, sigma=25)

        pressure = base + systems

        # Add low/high pressure centers
        num_systems = np.random.randint(1, 4)
        for _ in range(num_systems):
            center_y = np.random.randint(10, 90)
            center_x = np.random.randint(10, 90)
            y, x = np.ogrid[:self.grid_size[0], :self.grid_size[1]]
            mask = np.exp(-((x - center_x)**2 + (y - center_y)**2) / (20**2))
            pressure += mask * np.random.uniform(-25, 25)

        pressure = gaussian_filter(pressure, sigma=4)
        pressure = np.clip(pressure, 970, 1035)

        return pressure

    def generate_storm_cells(self, cape: np.ndarray, shear: np.ndarray,
                           num_cells: int = None) -> List[Dict]:
        """
        Generate individual storm cell data
        Returns list of storm cell properties
        """
        if num_cells is None:
            # More cells in high CAPE/shear environments
            severity_map = (cape / cape.max() + shear / shear.max()) / 2
            num_cells = int(np.random.uniform(3, 15) * severity_map.mean())

        cells = []
        lons, lats = self.generate_coordinate_grid()

        for i in range(num_cells):
            # Find high CAPE/shear locations for cell placement
            combined = cape * (1 + shear / 40)
            weights = combined.flatten()
            weights = weights / weights.sum()

            idx = np.random.choice(len(weights), p=weights)
            y, x = np.unravel_index(idx, self.grid_size)

            # Cell properties
            cell_cape = cape[y, x]
            cell_shear = shear[y, x]

            # Determine cell type based on environment
            if cell_cape > 2500 and cell_shear > 40:
                cell_type = "Supercell"
                intensity = np.random.uniform(0.7, 1.0)
            elif cell_cape > 2000 and cell_shear > 25:
                cell_type = "Severe"
                intensity = np.random.uniform(0.5, 0.8)
            elif cell_cape > 1000:
                cell_type = "Ordinary"
                intensity = np.random.uniform(0.2, 0.5)
            else:
                cell_type = "Weak"
                intensity = np.random.uniform(0.1, 0.3)

            # Storm motion (influenced by shear)
            speed = np.random.uniform(20, 60)  # km/h
            direction = np.random.uniform(0, 360)

            # Reflectivity (dBZ)
            max_dbz = 40 + intensity * 40

            cells.append({
                'id': i,
                'lat': float(lats[y, x]),
                'lon': float(lons[y, x]),
                'type': cell_type,
                'intensity': intensity,
                'cape': float(cell_cape),
                'shear': float(cell_shear),
                'max_dbz': max_dbz,
                'speed': speed,
                'direction': direction,
                'vrotation': np.random.uniform(0, 0.025) if cell_type == "Supercell" else 0,
                'hail_size': max(0, intensity * 2.5 - 0.5),  # inches
                'wind_gust': 30 + intensity * 70,  # mph
                'tornado_prob': min(0.15, intensity * 0.2) if cell_type == "Supercell" else 0
            })

        return cells

    def generate_complete_dataset(self, seed: int = None) -> Dict:
        """
        Generate a complete weather dataset for thunderstorm analysis
        """
        if seed is not None:
            np.random.seed(seed)

        lons, lats = self.generate_coordinate_grid()
        cape = self.generate_cape_field(seed)
        shear = self.generate_shear_field(seed)
        helicity = self.generate_helicity_field(seed)
        dewpoint = self.generate_dewpoint_field(seed)
        temperature = self.generate_temperature_field(dewpoint, seed)
        pressure = self.generate_pressure_field(seed)
        lifted_index = self.generate_lifted_index(cape)

        # Generate storm cells
        cells = self.generate_storm_cells(cape, shear)

        return {
            'lons': lons,
            'lats': lats,
            'cape': cape,
            'shear': shear,
            'helicity': helicity,
            'dewpoint': dewpoint,
            'temperature': temperature,
            'pressure': pressure,
            'lifted_index': lifted_index,
            'storm_cells': cells,
            'valid_time': datetime.now(),
            'forecast_hour': 0
        }

    def generate_forecast_sequence(self, num_hours: int = 48,
                                  seed: int = None) -> List[Dict]:
        """
        Generate a sequence of forecast hours
        """
        forecasts = []

        for hour in range(num_hours):
            data = self.generate_complete_dataset(seed=seed + hour if seed else None)
            data['forecast_hour'] = hour
            data['valid_time'] = datetime.now() + timedelta(hours=hour)
            forecasts.append(data)

        return forecasts
