import numpy as np
import pandas as pd
from brian2 import *

# Constant: Energetic constraint
EFFICIENCY = 0.85

def simulate_ncnf_dynamics(input_signals, surface_reactivity):
    """
    Simulates the catalytic breakdown efficiency per input stimulus.
    E_out = E_in * efficiency * Reactivity_Factor
    """
    E_in = np.array(input_signals)
    R = np.array(surface_reactivity)
    E_out = E_in * EFFICIENCY * R
    
    # Physics check: Conservation of energy (E_out <= E_in)
    E_out = np.where(E_out > E_in, E_in * EFFICIENCY, E_out)
    return E_out

# Brian2 spiking neuron model for intention recognition triggering
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(1, eqs, threshold='v > 0.8', reset='v = 0')
group.I = 1.2

# Generate data sweep
stimuli = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
reactivity = [0.9, 0.85, 0.82, 0.79, 0.75, 0.72]
output = simulate_ncnf_dynamics(stimuli, reactivity)

# Constructing data frame for validation
df_sweep = pd.DataFrame({
    'Input_Pulse_Energy': stimuli,
    'Surface_Reactivity_Factor': reactivity,
    'Output_Degradation_Energy': output,
    'System_Loss': np.array(stimuli) - output,
    'Efficiency_Check': np.array(output) / np.array(stimuli)
})

print("--- NCNF PERFORMANCE SWEEP ---")
print(df_sweep.to_string(index=False))

# SMILES representation of the target polymer (PET fragment for breakdown)
# [C@@H] denotes the interface where degradation occurs
smiles_target = "O=C(O)c1ccc(C(=O)O)cc1"
print(f"\nTarget Catalyst Substrate SMILES: {smiles_target}")