import numpy as np, sidescan_engine_v4 as v4, sidescan_engine_v41 as v41
from seafloor_physics import *
from reproduce_table1 import SONAR, SEAFLOOR, OBJECTS
K=dict(scene_length_m=80.0)
def test_calibrated_equals_v4():
    a,ma=v4.render_sss_image(SONAR,SEAFLOOR,OBJECTS,**K); b,mb=v41.render_sss_image(SONAR,SEAFLOOR,OBJECTS,seafloor_model="calibrated",**K)
    assert np.array_equal(a,b); assert np.array_equal(ma["shadow_mask"],mb["shadow_mask"])
def test_angles_complementary():
    _,m=v41.render_sss_image(SONAR,SEAFLOOR,OBJECTS,**K)
    for o in m["objects_gt"]: assert abs(o["grazing_angle_deg"]+o["incidence_angle_deg"]-90)<1e-9
    assert abs(m["objects_gt"][0]["grazing_angle_deg"]-22.6199)<1e-3      # atan(5/12)
def test_absorption_reference():      # Ainslie & McColm (1998), independent formula
    f,T,S,D,pH=450.,25.,35.,10.,8.; z=D/1000
    f1=.78*np.sqrt(S/35)*np.exp(T/26); f2=42*np.exp(T/17)
    am=.106*f1*f*f/(f*f+f1*f1)*np.exp((pH-8)/.56)+.52*(1+T/43)*(S/35)*f2*f*f/(f*f+f2*f2)*np.exp(-z/6)+.00049*f*f*np.exp(-(T/27+z/17))
    fg=francois_garrison(f,T,S,D,pH); print("FG",fg,"AM",am,"v4",SONAR.alpha_dB_per_km); assert abs(fg/am-1)<.1
def test_sediment_offset_and_full_tvg_flat():
    x=np.linspace(5,50,400); ac=AcousticParams()
    assert np.ptp(echo_level_dB(x,SONAR,-25,ac))<1e-9
    ac=AcousticParams(tvg="none"); d=echo_level_dB(x,SONAR,-15,ac)-echo_level_dB(x,SONAR,-25,ac); assert np.allclose(d,10)
def test_far_field_slope():           # no beam/absorption: 40logr spread, +10 area, Lambert -20 => -50 dB/decade
    ac=AcousticParams(tvg="none",use_beam=False); x=np.array([200.,2000.])
    a=francois_garrison(SONAR.frequency_kHz,25,35,10,8); e=echo_level_dB(x,SONAR,-25,ac)+2*a*np.hypot(x,5)/1000
    assert abs((e[1]-e[0])+50)<.05
