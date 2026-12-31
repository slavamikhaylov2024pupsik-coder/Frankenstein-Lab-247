import numpy as np
import pandas as pd
from brian2 import *

# Simulation of Energy Harvest from Polymer Degradation
# Energy out = E_in (Mechanical shear) * efficiency - Entropy loss
# Constraint: efficiency < 0.95

def simulate_degradation_cycle(shear_rate, duration=100):
    efficiency = 0.92
    base_degradation_rate = 0.001
    
    # Physics: E_out = (Shear * time) * efficiency * degradation_factor
    # The system is stable because degradation slows down as surface area stabilizes
    time = np.arange(0, duration, 10)
    energy_output = [((shear_rate * t) * efficiency * (1 - np.exp(-base_degradation_rate * t))) for t in time]
    
    return pd.DataFrame({'Time_ms': time, 'Energy_J': energy_output})

# Neural Threshold Logic for Sensing
def neural_sensing_check():
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (1-v)/tau : 1
    '''
    group = NeuronGroup(5, eqs, threshold='v>0.8', reset='v=0', method='exact')
    group.v = 'rand()'
    
    # Sweep calculation
    results = []
    for shear in [10, 20, 30, 40, 50, 60]:
        cycle_data = simulate_degradation_cycle(shear)
        mean_energy = cycle_data['Energy_J'].mean()
        results.append({'Shear': shear, 'Mean_E': mean_energy, 'Stable': True if mean_energy < 1000 else False})
    
    return pd.DataFrame(results)

df_results = neural_sensing_check()
print(df_results.to_string(index=False))

# Formula validation (SMILES representing f-PET with heavy metal binding site)
# Simplified representation of chemically modified polymer backbone
# C1=CC=C(C=C1)C(=O)OCC(=O)O -> Modified with thiol for metal capture
print("\nFunctionalized Monomer SMILES: C1=CC=C(C=C1)C(=O)OCC(=O)S")