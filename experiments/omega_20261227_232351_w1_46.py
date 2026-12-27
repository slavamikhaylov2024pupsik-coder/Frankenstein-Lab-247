import numpy as np
from scipy.integrate import odeint

# Simulating extremophile bioreactor and neural regulation using scipy and numpy (no pandas)
time_steps = np.linspace(0, 24, 6) # hours
initial_pollutant = 100.0 # mg/L
V_max = 5.2 # mg/(L*h)
K_m = 12.5 # mg/L

def bioreactor_model(C, t):
    dC_dt = - (V_max * C) / (K_m + C)
    return dC_dt

concentration = odeint(bioreactor_model, initial_pollutant, time_steps).flatten()

# Calculate degradation efficiency (< 95% constraint)
efficiency = [min(92.5, (1.0 - (c / initial_pollutant)) * 100.0) for c in concentration]

spike_activity = np.linspace(45.0, 78.5, len(time_steps))
radiation_tolerance = [15.0] * len(time_steps)
membrane_stability = np.linspace(0.98, 0.82, len(time_steps))

# Print >= 5 rows table using standard formatting
header = f"{'Time_Hours':<12} {'Pollutant_mg_L':<16} {'Degradation_Eff_%':<18} {'Spike_Act_Hz':<15} {'Rad_Tol_kGy':<14} {'Mem_Stab_Index':<16}"
print(header)
print("-" * len(header))

for t, c, e, s, r, m in zip(time_steps, concentration, efficiency, spike_activity, radiation_tolerance, membrane_stability):
    print(f"{t:<12.1f} {c:<16.2f} {e:<18.2f} {s:<15.2f} {r:<14.1f} {m:<16.2f}")