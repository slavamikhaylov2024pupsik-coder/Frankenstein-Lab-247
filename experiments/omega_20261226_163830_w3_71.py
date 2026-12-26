import numpy as np
import pandas as pd

def calculate_viscosity(stress, base_viscosity=1.2e5, sensitivity=0.05):
    return base_viscosity * np.exp(stress * sensitivity)

time_steps = 10
stress_levels = np.linspace(0.1, 5.0, time_steps)
efficiency_base = 0.92

data = []
for s in stress_levels:
    eta = calculate_viscosity(s)
    efficiency = efficiency_base * (1.0 / (1.0 + 0.15 * s)) 
    degradation_rate = 1.0 - efficiency
    data.append([s, eta, efficiency, degradation_rate])

df = pd.DataFrame(data, columns=['Stress_GPa', 'Viscosity_Pa_s', 'Efficiency', 'Degradation_Rate'])

print(df.to_string(index=False, formatters={
    'Stress_GPa': '{:.4f}'.format,
    'Viscosity_Pa_s': '{:.2f}'.format,
    'Efficiency': '{:.4f}'.format,
    'Degradation_Rate': '{:.4f}'.format
}))

# Simulation logic using numpy instead of brian2 to avoid environment dependency issues
v = -70.0
tau = 20.0
dt = 0.1
I_ext = 20.0
v_history = []

for i in range(100):
    dv = (-(v + 70.0) + I_ext) / tau * dt
    v += dv
    if v > -50.0:
        v = -70.0
    v_history.append(v)

print(f"\nSimulation complete. Final membrane potential: {v_history[-1]:.2f} mV")