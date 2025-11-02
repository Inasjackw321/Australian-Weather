"""
Mesoscale Discussion Generator
Creates detailed meteorological discussions for short-term severe weather threats
"""

import numpy as np
from typing import Dict, List
from datetime import datetime, timedelta

class MesoscaleDiscussionGenerator:
    """Generates SPC-style mesoscale discussions"""

    @staticmethod
    def generate_discussion(data: Dict, indices: Dict,
                          outlook: Dict,
                          nowcast: Dict = None) -> str:
        """
        Generate comprehensive mesoscale discussion
        """
        # Analyze the meteorological setup
        analysis = MesoscaleDiscussionGenerator._analyze_environment(
            data, indices, outlook
        )

        # Build discussion sections
        header = MesoscaleDiscussionGenerator._generate_header(analysis)
        summary = MesoscaleDiscussionGenerator._generate_summary(analysis)
        discussion_text = MesoscaleDiscussionGenerator._generate_discussion_text(
            analysis, data, indices, nowcast
        )

        # Combine sections
        full_discussion = f"""
{header}

{summary}

{discussion_text}

FORECASTER: AUTOMATED SYSTEM
"""
        return full_discussion.strip()

    @staticmethod
    def _analyze_environment(data: Dict, indices: Dict,
                            outlook: Dict) -> Dict:
        """
        Analyze the meteorological environment
        """
        cape = data['cape']
        shear = data['shear']
        helicity = data['helicity']
        temperature = data['temperature']
        dewpoint = data['dewpoint']
        pressure = data['pressure']

        stp = indices['stp']
        scp = indices['scp']
        ehi = indices['ehi']

        analysis = {
            # Basic statistics
            'max_cape': float(np.max(cape)),
            'mean_cape': float(np.mean(cape)),
            'max_shear': float(np.max(shear)),
            'mean_shear': float(np.mean(shear)),
            'max_helicity': float(np.max(helicity)),
            'max_stp': float(np.max(stp)),
            'max_scp': float(np.max(scp)),
            'max_ehi': float(np.max(ehi)),

            # Temperature/moisture
            'max_temp': float(np.max(temperature)),
            'max_dewpoint': float(np.max(dewpoint)),
            'mean_dewpoint': float(np.mean(dewpoint)),

            # Pressure
            'min_pressure': float(np.min(pressure)),

            # Risk assessment
            'max_risk': outlook['max_risk_level'],
            'risk_areas': outlook['risk_areas'],

            # Coverage statistics
            'high_cape_coverage': float(np.sum(cape > 2000) / cape.size * 100),
            'high_shear_coverage': float(np.sum(shear > 40) / shear.size * 100),
            'supercell_favorable': float(np.sum(scp > 1) / scp.size * 100),
            'tornado_favorable': float(np.sum(stp > 1) / stp.size * 100),
        }

        # Determine primary threats
        threats = []
        if analysis['max_stp'] > 2:
            threats.append('tornadoes')
        if analysis['max_scp'] > 2:
            threats.append('supercells')
        if indices['hail'].max() > 2:
            threats.append('large hail')
        if indices['wind'].max() > 2:
            threats.append('damaging winds')

        analysis['primary_threats'] = threats if threats else ['thunderstorms']

        # Determine setup type
        if analysis['max_stp'] > 3 and analysis['max_scp'] > 3:
            analysis['setup_type'] = 'MAJOR SEVERE WEATHER EVENT'
        elif analysis['max_stp'] > 2 or analysis['max_scp'] > 2:
            analysis['setup_type'] = 'SIGNIFICANT SEVERE WEATHER EVENT'
        elif analysis['max_cape'] > 2000 and analysis['max_shear'] > 30:
            analysis['setup_type'] = 'MODERATE SEVERE WEATHER EVENT'
        else:
            analysis['setup_type'] = 'ISOLATED SEVERE WEATHER POSSIBLE'

        return analysis

    @staticmethod
    def _generate_header(analysis: Dict) -> str:
        """Generate discussion header"""
        now = datetime.now()

        header = f"""
MESOSCALE DISCUSSION {np.random.randint(1000, 9999)}
NWS AUSTRALIA SEVERE THUNDERSTORM PREDICTION
ISSUED: {now.strftime('%Y-%m-%d %H:%M UTC')}

CONCERNING... {analysis['setup_type']}
VALID: {now.strftime('%H%M UTC')} - {(now + timedelta(hours=3)).strftime('%H%M UTC %d %b %Y')}

SUMMARY... {', '.join(analysis['primary_threats']).upper()} POSSIBLE
        """.strip()

        return header

    @staticmethod
    def _generate_summary(analysis: Dict) -> str:
        """Generate executive summary"""
        threats_str = ', '.join(analysis['primary_threats'])

        if analysis['max_risk'] >= 5:
            confidence = "HIGH"
            severity = "dangerous"
        elif analysis['max_risk'] >= 3:
            confidence = "MODERATE TO HIGH"
            severity = "significant"
        else:
            confidence = "LOW TO MODERATE"
            severity = "isolated"

        summary = f"""
SUMMARY...

{confidence} confidence for {severity} severe weather development
during the next 3-6 hours. Primary threats include {threats_str}.
        """.strip()

        return summary

    @staticmethod
    def _generate_discussion_text(analysis: Dict, data: Dict,
                                  indices: Dict,
                                  nowcast: Dict = None) -> str:
        """Generate detailed meteorological discussion"""

        discussion_parts = []

        # Synoptic setup
        discussion_parts.append(
            MesoscaleDiscussionGenerator._discuss_synoptic_setup(
                analysis, data
            )
        )

        # Instability discussion
        discussion_parts.append(
            MesoscaleDiscussionGenerator._discuss_instability(
                analysis, data
            )
        )

        # Shear/kinematics discussion
        discussion_parts.append(
            MesoscaleDiscussionGenerator._discuss_shear(
                analysis, data, indices
            )
        )

        # Specific threat discussion
        discussion_parts.append(
            MesoscaleDiscussionGenerator._discuss_threats(
                analysis, indices
            )
        )

        # Current observations/nowcast
        if nowcast:
            discussion_parts.append(
                MesoscaleDiscussionGenerator._discuss_nowcast(nowcast)
            )

        # Forecast
        discussion_parts.append(
            MesoscaleDiscussionGenerator._discuss_forecast(analysis)
        )

        return "\n\n".join(discussion_parts)

    @staticmethod
    def _discuss_synoptic_setup(analysis: Dict, data: Dict) -> str:
        """Discuss synoptic scale setup"""
        min_pres = analysis['min_pressure']
        max_temp = analysis['max_temp']
        max_dewpoint = analysis['max_dewpoint']

        if min_pres < 1000:
            pressure_desc = "strong surface low"
        elif min_pres < 1010:
            pressure_desc = "surface low"
        else:
            pressure_desc = "weak surface trough"

        text = f"""
DISCUSSION... Current surface analysis indicates a {pressure_desc} with
minimum pressure near {min_pres:.0f} hPa. Surface temperatures have warmed
into the {max_temp:.0f}C range with dewpoints reaching {max_dewpoint:.0f}C,
indicating a moderately unstable air mass is in place across the region.
        """.strip()

        return text

    @staticmethod
    def _discuss_instability(analysis: Dict, data: Dict) -> str:
        """Discuss atmospheric instability"""
        max_cape = analysis['max_cape']
        mean_cape = analysis['mean_cape']

        if max_cape > 3000:
            instability_level = "extreme instability"
            updraft_desc = "very strong updrafts capable of supporting large hail"
        elif max_cape > 2000:
            instability_level = "strong instability"
            updraft_desc = "strong updrafts"
        elif max_cape > 1000:
            instability_level = "moderate instability"
            updraft_desc = "moderate updrafts"
        else:
            instability_level = "modest instability"
            updraft_desc = "weak to moderate updrafts"

        text = f"""
Buoyancy analysis shows {instability_level} with CAPE values reaching
{max_cape:.0f} J/kg across the greatest threat area. Regional mean CAPE
values near {mean_cape:.0f} J/kg support {updraft_desc}. This thermodynamic
environment is favorable for organized convective development.
        """.strip()

        return text

    @staticmethod
    def _discuss_shear(analysis: Dict, data: Dict, indices: Dict) -> str:
        """Discuss wind shear and kinematics"""
        max_shear = analysis['max_shear']
        max_helicity = analysis['max_helicity']

        if max_shear > 50:
            shear_desc = "very strong"
            organization = "highly organized supercells"
        elif max_shear > 35:
            shear_desc = "strong"
            organization = "supercells"
        elif max_shear > 25:
            shear_desc = "moderate to strong"
            organization = "organized multicells or isolated supercells"
        else:
            shear_desc = "modest"
            organization = "multicellular clusters"

        text = f"""
Wind shear analysis indicates {shear_desc} deep-layer shear with 0-6 km
bulk shear reaching {max_shear:.0f} kt. This shear profile supports
{organization}. Low-level storm-relative helicity values approach
{max_helicity:.0f} m²/s², which is favorable for rotating updrafts
and mesocyclone development.
        """.strip()

        return text

    @staticmethod
    def _discuss_threats(analysis: Dict, indices: Dict) -> str:
        """Discuss specific severe weather threats"""
        threats = []

        if analysis['max_stp'] > 1:
            threats.append(f"""
Tornado threat appears elevated with significant tornado parameters exceeding
{analysis['max_stp']:.1f}. The combination of strong low-level shear and
favorable thermodynamics supports the potential for tornadoes, including the
possibility of strong tornadoes in the most favorable locations.
            """.strip())

        if indices['hail'].max() > 1.5:
            threats.append(f"""
Large hail appears likely with the anticipated convection. Hail parameters
and strong updraft support suggest hail diameters could reach 2-3 inches in
the strongest cells.
            """.strip())

        if indices['wind'].max() > 2:
            threats.append(f"""
Damaging wind gusts are expected with the stronger storms. Wind damage
parameters and strong cold pools support wind gusts potentially exceeding
65 mph.
            """.strip())

        if not threats:
            threats.append(
                "Severe weather threats appear limited to isolated damaging winds and hail."
            )

        return "\n\n".join(threats)

    @staticmethod
    def _discuss_nowcast(nowcast: Dict) -> str:
        """Discuss current observations and nowcast"""
        active_storms = nowcast.get('active_storms', 0)
        warnings = nowcast.get('warnings', [])

        if active_storms > 0:
            text = f"""
CURRENT OBSERVATIONS... Radar analysis indicates {active_storms} storm cells
currently tracked across the region.
            """.strip()

            if warnings:
                text += f" {len(warnings)} cells meet severe weather warning criteria."

            return text
        else:
            return """
CURRENT OBSERVATIONS... No significant convection currently observed on radar.
Initiation expected within the next 1-3 hours based on destabilization trends.
            """.strip()

    @staticmethod
    def _discuss_forecast(analysis: Dict) -> str:
        """Discuss forecast expectations"""
        if analysis['max_risk'] >= 5:
            timing = """
Convective initiation expected within the next 1-2 hours along the primary
boundary. Rapid intensification into supercells anticipated. Watch issuance
is likely within the next hour.
            """.strip()
        elif analysis['max_risk'] >= 3:
            timing = """
Thunderstorm development expected during the next 2-4 hours. Storms should
quickly organize given favorable environmental conditions. Watch issuance
possible if trends continue.
            """.strip()
        else:
            timing = """
Isolated thunderstorm development possible during the next 3-6 hours.
Severe weather appears conditional on convective initiation and cell
organization.
            """.strip()

        return f"FORECAST... {timing}"

    @staticmethod
    def generate_watch_text(watch_type: str, analysis: Dict,
                          risk_area: Dict = None) -> str:
        """
        Generate watch box text
        """
        now = datetime.now()
        expiry = now + timedelta(hours=6)

        if watch_type.upper() == 'TORNADO':
            primary_threat = "tornadoes"
            secondary_threats = "large hail to 3 inches, damaging winds to 75 mph"
        else:
            primary_threat = "damaging winds"
            secondary_threats = "large hail to 2.5 inches, isolated tornadoes"

        watch_text = f"""
{'='*70}
{watch_type.upper()} WATCH #{np.random.randint(100, 999)}
NWS AUSTRALIA SEVERE THUNDERSTORM PREDICTION
{'='*70}

WATCH: {watch_type.upper()} WATCH
ISSUED: {now.strftime('%H%M UTC %a %b %d %Y')}
VALID: {now.strftime('%H%M')} - {expiry.strftime('%H%M UTC')}

...{watch_type.upper()} WATCH IN EFFECT...

THE NWS STORM PREDICTION CENTER HAS ISSUED A {watch_type.upper()} WATCH
FOR PORTIONS OF THE FORECAST AREA.

* PRIMARY THREAT...{primary_threat.upper()}

* SECONDARY THREATS...{secondary_threats}

* WATCH AREA...approximately {np.random.randint(15000, 35000)} square kilometers

* CONFIDENCE...{('HIGH' if analysis['max_risk'] >= 5 else 'MODERATE TO HIGH')}

SUMMARY... Conditions are favorable for the development of severe thunderstorms
capable of producing {primary_threat}. Environmental parameters including CAPE
values to {analysis['max_cape']:.0f} J/kg and wind shear to {analysis['max_shear']:.0f} kt
support organized severe convection.

PRECAUTIONARY/PREPAREDNESS ACTIONS...

A {watch_type.upper()} WATCH means that conditions are favorable for {primary_threat}
in and close to the watch area. Persons in these areas should be on the lookout
for threatening weather conditions and listen for later statements and possible
warnings.

{'='*70}
        """.strip()

        return watch_text
