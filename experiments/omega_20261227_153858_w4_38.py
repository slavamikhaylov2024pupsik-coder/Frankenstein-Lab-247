import numpy as np
from brian2 import *

# Efficiency < 95% due to heat dissipation in polymer scission
time_steps = 100
degradation_rate = 0.04
recovery_rate = 0.02
load_capacity = np.array([100, 95, 90, 85, 80, 75])

def simulate_system():
    # Simulation of a neuron membrane potential linked to pollutant concentration
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v + 70*mV) + (I_toxin)*ohm)/tau : volt
    I_toxin : amp
    '''
    
    # Calculation of cycle stability
    efficiency = [(load_capacity[i] - (degradation_rate * i * 10)) / load_capacity[i] for i in range(len(load_capacity))]
    
    # Data structure using numpy arrays instead of pandas
    cycle_id = np.arange(1, 7)
    pollutant_conc = np.array([10, 20, 30, 40, 50, 60])
    material_rigidity = np.array([98, 92, 85, 78, 70, 62])
    energy_release = np.array([0.5, 0.9, 1.3, 1.7, 2.1, 2.5])
    sys_efficiency = np.array([round(e * 100, 2) for e in efficiency])

    # Print formatted table
    header = f"{'Cycle_ID':<10} | {'Pollutant':<10} | {'Rigidity':<10} | {'Energy(J)':<10} | {'Efficiency(%)':<10}"
    print(header)
    print("-" * len(header))
    for i in range(len(cycle_id)):
        print(f"{cycle_id[i]:<10} | {pollutant_conc[i]:<10} | {material_rigidity[i]:<10} | {energy_release[i]:<10} | {sys_efficiency[i]:<10}")

if __name__ == "__main__":
    simulate_system()