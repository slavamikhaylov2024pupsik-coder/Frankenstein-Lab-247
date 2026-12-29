import numpy as np
import scipy.integrate as integrate

def entropic_cycle_simulation():
    time_steps = 100
    t = np.linspace(0, 10, time_steps)
    
    # Physics parameters for degradation-powered fluid-rigid oscillation
    k_deg = 0.15 # Degradation rate
    viscosity = np.zeros(time_steps)
    rigidity = np.zeros(time_steps)
    pressure = np.zeros(time_steps)
    efficiency = np.zeros(time_steps)
    
    for i, time in enumerate(t):
        # A and non-A simultaneous modeling: Rigidity decreases as fluid pressure increases
        rigidity[i] = 100.0 * np.exp(-k_deg * time) + 10.0 * np.sin(time)
        viscosity[i] = 1.0 / (0.05 + rigidity[i] * 0.01)
        pressure[i] = 50.0 * (1.0 - np.exp(-k_deg * time)) * np.cos(time)
        # Efficiency strictly bounded < 95% due to thermodynamic loss in degradation
        efficiency[i] = 85.0 * (1.0 - 0.1 * np.abs(pressure[i]) / (1.0 + np.abs(pressure[i])))
        
    return t, rigidity, viscosity, pressure, efficiency

t, rig, visc, press, eff = entropic_cycle_simulation()

print("Time(s) | Rigidity(kPa) | Viscosity(Pa*s) | Pressure(kPa) | Efficiency(%)")
print("-" * 65)
for i in range(0, len(t), 15):
    print(f"{t[i]:7.2f} | {rig[i]:13.2f} | {visc[i]:15.4f} | {press[i]:13.2f} | {eff[i]:13.2f}")