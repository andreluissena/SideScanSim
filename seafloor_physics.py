"""Physical seafloor model for SideScanSim (sonar equation, stationary flat seabed).

EL(r) = SL - 2*TL(r) + BS(g) + 10*log10(A) + 2*B(g) + TVG(r)
TL = 20*log10(r) + alpha*r/1000 ; BS = BS0 + 10*log10(sin^2 g) (Lambert)
A  = phi*r * min(c*tau/(2*cos g), h*psi/sin^2 g)   ; g = grazing angle
"""
from dataclasses import dataclass
import numpy as np


@dataclass
class AcousticParams:
    temperature_C: float = 25.0
    salinity_ppt: float = 35.0
    depth_m: float = 10.0
    pH: float = 8.0
    vertical_beam_deg: float = 60.0     # -3 dB full width; assumption, set per sonar
    depression_deg: float = 30.0        # beam axis below horizontal
    use_beam: bool = True
    tvg: str = "full"                   # none | spreading | full
    tvg_ref_range_m: float = 20.0


def francois_garrison(f_kHz, T=25.0, S=35.0, D=10.0, pH=8.0):
    """Absorption in sea water [dB/km], Francois & Garrison (1982)."""
    c = 1412 + 3.21*T + 1.19*S + 0.0167*D
    th = T + 273.0
    A1 = 8.86/c * 10**(0.78*pH - 5); f1 = 2.8*np.sqrt(S/35) * 10**(4 - 1245/th)
    A2 = 21.44*S/c*(1 + 0.025*T); P2 = 1 - 1.37e-4*D + 6.2e-9*D**2
    f2 = 8.17*10**(8 - 1990/th)/(1 + 0.0018*(S - 35))
    if T <= 20: A3 = 4.937e-4 - 2.59e-5*T + 9.11e-7*T**2 - 1.50e-8*T**3
    else:       A3 = 3.964e-4 - 1.146e-5*T + 1.45e-7*T**2 - 6.5e-10*T**3
    P3 = 1 - 3.83e-5*D + 4.9e-10*D**2
    f = f_kHz
    return A1*f1*f**2/(f**2 + f1**2) + A2*P2*f2*f**2/(f**2 + f2**2) + A3*P3*f**2


def echo_level_dB(x_m, sonar, BS0_dB, ac: AcousticParams, SL_dB=0.0):
    """Relative echo level [dB] versus ground range, before display scaling."""
    h = sonar.altitude_m; r = np.hypot(x_m, h); g = np.arctan2(h, x_m)
    a = francois_garrison(sonar.frequency_kHz, ac.temperature_C, ac.salinity_ppt, ac.depth_m, ac.pH)
    psi = np.radians(ac.vertical_beam_deg)
    pulse = sonar.sound_speed_mps*sonar.pulse_duration_us*1e-6/(2*np.maximum(np.cos(g), 1e-6))
    area = sonar.beam_width_along_rad*r*np.minimum(pulse, h*psi/np.sin(g)**2)
    lam = 20*np.log10(np.sin(g)); TL = 20*np.log10(r) + a*r/1000
    beam = -12*((g - np.radians(ac.depression_deg))/psi)**2 if ac.use_beam else 0.0   # one way
    gain = {"none": 0.0, "spreading": 2*TL, "full": 2*TL - 10*np.log10(area) - lam - 2*beam}
    if ac.tvg not in gain: raise ValueError("tvg must be none, spreading or full")
    return SL_dB - 2*TL + BS0_dB + lam + 10*np.log10(area) + 2*beam + gain[ac.tvg]


def physical_profile(x_m, sonar, BS0_dB, ac: AcousticParams, target=0.17):
    """Linear amplitude (0-1). Medium sand (-25 dB) maps to `target` at the reference range."""
    xr = np.array([np.sqrt(max(ac.tvg_ref_range_m**2 - sonar.altitude_m**2, 1.0))])
    ref = echo_level_dB(xr, sonar, -25.0, ac)[0]
    return np.clip(target*10**((echo_level_dB(x_m, sonar, BS0_dB, ac) - ref)/20), 0, 1).astype(np.float32)
