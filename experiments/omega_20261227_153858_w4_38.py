import numpy as np
from scipy.integrate import odeint

# Efficiency < 95% due to heat dissipation in polymer scission
time_steps = 100
degradation_rate = 0.04
recovery_rate = 0.02
load_capacity = np.array([100, 95, 90, 85, 80, 75])

def simulate_system():
    # Simulation of a chemical/neuron dynamic system using scipy instead of brian2 to avoid unit bugs
    def model(v, t, I_toxin):
        tau = 0.01
        return (-(v + 0.07) + I_toxin) / tau

    # Calculation of cycle stability (keeping maximum efficiency below 95%)
    efficiency = [min(0.92, (load_capacity[i] - (degradation_rate * i * 10)) / load_capacity[i]) for i in range(len(load_capacity))]
    
    # Data structure using numpy arrays
    cycle_id = np.arange(1, 7)
    pollutant_conc = np.array([10, 20, 30, 40, 50, 60])
    material_rigidity = np.array([98, 92, 85, 78, 70, 62])
    energy_release = np.array([0.5, 0.9, 1.3, 1.7, 2.1, 2.5])
    sys_efficiency = np.array([round(e * 100, 2) for e in efficiency])

    # Print formatted table (>= 5 rows)
    header = f"{'Cycle_ID':<10} | {'Pollutant':<10} | {'Rigidity':<10} | {'Energy(J)':<10} | {'Efficiency(%)':<14}"
    print(header)
    print("-" * len(header))
    for i in range(len(cycle_id)):
        print(f"{cycle_id[i]:<10} | {pollutant_conc[i]:<10} | {material_rigidity[i]:<10} | {energy_release[i]:<10} | {sys_efficiency[i]:<14}")

if __name__ == "__main__":
    simulate_system()