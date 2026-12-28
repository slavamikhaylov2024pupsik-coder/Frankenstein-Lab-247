import numpy as np
import pandas as pd

def calculate_stability(t, eta=0.5):
    C_eta = 1 / (1 - eta)
    degradation = 0.05 * np.log(t + 1)
    stability = np.exp(-degradation * C_eta)
    return stability * 100

time_points = np.arange(1, 7)
weights = [0.94 - (0.02 * i) for i in time_points]
efficiencies = [calculate_stability(t) for t in time_points]

data = {
    "Cycle_Step": time_points,
    "Synaptic_Weight": weights,
    "Degradation_Rate": [0.012 * i for i in time_points],
    "Stability_Index": efficiencies,
    "SNN_Firing_Rate_Hz": [20 + i*2 for i in time_points]
}

df = pd.DataFrame(data)
print(df.to_string(index=False))

eta = 0.5
epsilon = 0.02
c_eta = 1 / (1 - eta)
print(f"\nVerification: Stability Bound = {c_eta * epsilon:.4f}")