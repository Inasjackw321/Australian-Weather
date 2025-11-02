"""
Advanced Meteorological Calculations
Implements professional weather analysis formulas used by NWS/SPC
"""

import numpy as np
from typing import Dict, Tuple
from scipy.ndimage import gaussian_filter, sobel

class MeteorologicalCalculations:
    """Advanced meteorological parameter calculations"""

    @staticmethod
    def calculate_significant_tornado_parameter(cape: np.ndarray, shear: np.ndarray,
                                                helicity: np.ndarray,
                                                lifted_index: np.ndarray) -> np.ndarray:
        """
        Calculate Significant Tornado Parameter (STP)
        STP > 1 indicates favorable conditions for significant tornadoes
        """
        # Normalize components
        cape_term = (cape / 1500.0)
        shear_term = (shear / 40.0)  # 40 kt threshold
        helicity_term = (helicity / 150.0)  # 150 m²/s² threshold
        li_term = np.clip((-1 * lifted_index) / 6.0, 0, None)

        # Combined parameter
        stp = cape_term * shear_term * helicity_term * li_term

        # Apply caps
        stp = np.where(cape < 100, 0, stp)
        stp = np.where(shear < 12, 0, stp)
        stp = np.where(helicity < 50, 0, stp)

        return np.clip(stp, 0, 10)

    @staticmethod
    def calculate_supercell_composite(cape: np.ndarray, shear: np.ndarray,
                                     helicity: np.ndarray) -> np.ndarray:
        """
        Calculate Supercell Composite Parameter (SCP)
        SCP > 1 indicates favorable environment for supercells
        """
        cape_term = (cape / 1000.0)
        shear_term = (shear / 20.0)
        helicity_term = (helicity / 100.0)

        scp = cape_term * shear_term * helicity_term

        # Apply environmental thresholds
        scp = np.where(cape < 50, 0, scp)
        scp = np.where(shear < 10, 0, scp)

        return np.clip(scp, 0, 10)

    @staticmethod
    def calculate_energy_helicity_index(cape: np.ndarray,
                                       helicity: np.ndarray) -> np.ndarray:
        """
        Calculate Energy-Helicity Index (EHI)
        EHI > 2 indicates strong tornado potential
        """
        ehi = (cape * helicity) / 160000.0

        ehi = np.where(cape < 250, 0, ehi)
        ehi = np.where(helicity < 50, 0, ehi)

        return np.clip(ehi, 0, 8)

    @staticmethod
    def calculate_derecho_composite(cape: np.ndarray, shear: np.ndarray,
                                   temperature: np.ndarray) -> np.ndarray:
        """
        Calculate parameters favorable for derecho development
        (widespread damaging winds)
        """
        # High CAPE + strong shear + warm temps = derecho potential
        cape_term = cape / 2000.0
        shear_term = shear / 30.0
        temp_term = np.clip((temperature - 25) / 10.0, 0, 1)

        derecho_param = cape_term * shear_term * (1 + temp_term)

        return np.clip(derecho_param, 0, 5)

    @staticmethod
    def calculate_hail_parameter(cape: np.ndarray, shear: np.ndarray,
                                temperature: np.ndarray) -> np.ndarray:
        """
        Calculate Significant Hail Parameter (SHIP)
        Higher values indicate larger hail potential
        """
        # High CAPE + moderate shear + cold temps aloft = large hail
        cape_term = cape / 1500.0
        shear_term = shear / 25.0

        # Cooler surface temps slightly favor hail
        temp_term = np.clip(1.5 - (temperature - 20) / 15.0, 0.5, 1.5)

        ship = cape_term * shear_term * temp_term

        ship = np.where(cape < 500, 0, ship)
        ship = np.where(shear < 15, 0, ship)

        return np.clip(ship, 0, 6)

    @staticmethod
    def calculate_wind_parameter(cape: np.ndarray, shear: np.ndarray,
                                pressure: np.ndarray) -> np.ndarray:
        """
        Calculate severe wind gust potential
        """
        cape_term = cape / 1000.0
        shear_term = shear / 30.0

        # Lower pressure slightly enhances wind potential
        pressure_term = 1.0 + (1013 - pressure) / 30.0

        wind_param = cape_term * shear_term * pressure_term

        return np.clip(wind_param, 0, 5)

    @staticmethod
    def calculate_moisture_convergence(dewpoint: np.ndarray) -> np.ndarray:
        """
        Calculate moisture convergence zones
        High values indicate boundaries/fronts
        """
        # Calculate gradients in dewpoint
        grad_y = sobel(dewpoint, axis=0)
        grad_x = sobel(dewpoint, axis=1)

        # Total gradient magnitude
        moisture_conv = np.sqrt(grad_y**2 + grad_x**2)

        return gaussian_filter(moisture_conv, sigma=1.5)

    @staticmethod
    def calculate_lifted_condensation_level(temperature: np.ndarray,
                                           dewpoint: np.ndarray) -> np.ndarray:
        """
        Calculate Lifted Condensation Level (LCL) height in meters
        Lower LCL = lower cloud base = higher tornado potential
        """
        # Simplified LCL formula
        spread = temperature - dewpoint
        lcl = 125 * spread  # meters AGL

        return np.clip(lcl, 0, 3000)

    @staticmethod
    def calculate_bulk_richardson_number(cape: np.ndarray,
                                        shear: np.ndarray) -> np.ndarray:
        """
        Calculate Bulk Richardson Number (BRN)
        BRN 10-45 favors supercells, <10 favors multicells/squall lines
        """
        # Avoid division by zero
        shear_squared = np.maximum(shear**2, 1)
        brn = cape / (0.5 * shear_squared)

        return np.clip(brn, 0, 100)

    @staticmethod
    def calculate_vorticity_generation_parameter(shear: np.ndarray,
                                                 helicity: np.ndarray,
                                                 cape: np.ndarray) -> np.ndarray:
        """
        Calculate parameter for mesocyclone development
        """
        shear_term = shear / 30.0
        helicity_term = helicity / 200.0
        cape_term = np.clip(cape / 2000.0, 0, 1)

        vgp = shear_term * helicity_term * (1 + cape_term)

        return np.clip(vgp, 0, 5)

    @staticmethod
    def identify_convective_boundaries(temperature: np.ndarray,
                                      dewpoint: np.ndarray,
                                      pressure: np.ndarray) -> np.ndarray:
        """
        Identify potential convective boundaries (fronts, drylines, etc.)
        """
        # Temperature gradient
        temp_grad_y = sobel(temperature, axis=0)
        temp_grad_x = sobel(temperature, axis=1)
        temp_boundary = np.sqrt(temp_grad_y**2 + temp_grad_x**2)

        # Dewpoint gradient
        dewp_grad_y = sobel(dewpoint, axis=0)
        dewp_grad_x = sobel(dewpoint, axis=1)
        dewp_boundary = np.sqrt(dewp_grad_y**2 + dewp_grad_x**2)

        # Pressure gradient
        pres_grad_y = sobel(pressure, axis=0)
        pres_grad_x = sobel(pressure, axis=1)
        pres_boundary = np.sqrt(pres_grad_y**2 + pres_grad_x**2)

        # Combine boundaries
        combined_boundary = (
            temp_boundary / temp_boundary.max() +
            dewp_boundary / dewp_boundary.max() +
            pres_boundary / pres_boundary.max()
        )

        # Smooth and normalize
        boundary_strength = gaussian_filter(combined_boundary, sigma=2)
        boundary_strength = boundary_strength / boundary_strength.max()

        return boundary_strength

    @staticmethod
    def calculate_updraft_strength(cape: np.ndarray,
                                  temperature: np.ndarray) -> np.ndarray:
        """
        Estimate updraft velocity in m/s
        """
        # Simplified updraft calculation based on CAPE
        # w = sqrt(2 * CAPE)
        updraft = np.sqrt(2 * cape)

        # Enhance for very warm surface temps
        temp_factor = 1 + np.clip((temperature - 30) / 20.0, 0, 0.3)
        updraft *= temp_factor

        return updraft

    @staticmethod
    def calculate_storm_mode_parameter(cape: np.ndarray, shear: np.ndarray,
                                      helicity: np.ndarray,
                                      brn: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Determine likely storm mode (discrete, linear, multicell)
        """
        # Discrete supercells: High CAPE, high shear, moderate BRN
        discrete = np.zeros_like(cape)
        discrete = np.where(
            (cape > 1500) & (shear > 30) & (brn > 10) & (brn < 50) & (helicity > 150),
            1.0, discrete
        )

        # Linear systems (squall lines): High CAPE, very high shear, low BRN
        linear = np.zeros_like(cape)
        linear = np.where(
            (cape > 1000) & (shear > 35) & (brn < 15),
            1.0, linear
        )

        # Multicell clusters: Moderate CAPE, moderate shear
        multicell = np.zeros_like(cape)
        multicell = np.where(
            (cape > 800) & (cape < 2500) & (shear > 15) & (shear < 35),
            1.0, multicell
        )

        # Pulse storms: High CAPE, low shear
        pulse = np.zeros_like(cape)
        pulse = np.where(
            (cape > 1500) & (shear < 20),
            1.0, pulse
        )

        return {
            'discrete_supercells': gaussian_filter(discrete, sigma=1),
            'linear_systems': gaussian_filter(linear, sigma=1),
            'multicell_clusters': gaussian_filter(multicell, sigma=1),
            'pulse_storms': gaussian_filter(pulse, sigma=1)
        }

    @staticmethod
    def calculate_composite_indices(data: Dict) -> Dict[str, np.ndarray]:
        """
        Calculate all composite indices from weather data
        """
        calc = MeteorologicalCalculations()

        cape = data['cape']
        shear = data['shear']
        helicity = data['helicity']
        temperature = data['temperature']
        dewpoint = data['dewpoint']
        pressure = data['pressure']
        lifted_index = data['lifted_index']

        # Calculate BRN first as it's used by other functions
        brn = calc.calculate_bulk_richardson_number(cape, shear)

        indices = {
            'stp': calc.calculate_significant_tornado_parameter(
                cape, shear, helicity, lifted_index
            ),
            'scp': calc.calculate_supercell_composite(cape, shear, helicity),
            'ehi': calc.calculate_energy_helicity_index(cape, helicity),
            'derecho': calc.calculate_derecho_composite(cape, shear, temperature),
            'hail': calc.calculate_hail_parameter(cape, shear, temperature),
            'wind': calc.calculate_wind_parameter(cape, shear, pressure),
            'moisture_conv': calc.calculate_moisture_convergence(dewpoint),
            'lcl': calc.calculate_lifted_condensation_level(temperature, dewpoint),
            'brn': brn,
            'vorticity': calc.calculate_vorticity_generation_parameter(
                shear, helicity, cape
            ),
            'boundaries': calc.identify_convective_boundaries(
                temperature, dewpoint, pressure
            ),
            'updraft': calc.calculate_updraft_strength(cape, temperature),
        }

        # Add storm mode parameters
        storm_modes = calc.calculate_storm_mode_parameter(
            cape, shear, helicity, brn
        )
        indices.update(storm_modes)

        return indices
