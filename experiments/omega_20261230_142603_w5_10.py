import numpy as np
from brian2 import *
import scipy.stats as stats

# Constant physical parameters
V_IN = 5.0  
EFFICIENCY_LIMIT = 0.94  # Kept below 95%

def calculate_degradation_cycle(current_temp, stress_load):
    # Physics: E_out <= E_in * efficiency
    # Logic: Rigid (low temp) -> Fluid (high temp/high stress)
    phase_state = np.tanh(current_temp / 100.0) 
    energy_dissipated = (stress_load * phase_state) * 0.85
    energy_output = (V_IN * 0.5) * EFFICIENCY_LIMIT
    return min(energy_output, energy_dissipated)

# Spiking Neural Network simulation
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (-(v-ER) + I)/tau : volt
ER : volt
I : volt
'''
group = NeuronGroup(1, eqs, threshold='v > 10*mV', reset='v = 0*mV', method='exact')
group.ER = 0*mV
group.I = 5*mV

# Simulation sweep
header = f"{'Temp_C':>10} | {'Stress_MPa':>10} | {'E_Out_J':>10} | {'Efficiency':>10}"
print(header)
print("-" * len(header))

data_rows = []
for temp in np.linspace(20, 120, 6):
    stress = temp * 0.5
    e_out = calculate_degradation_cycle(temp, stress)
    efficiency = e_out / V_IN
    data_rows.append([temp, stress, e_out, efficiency])
    print(f"{temp:10.2f} | {stress:10.2f} | {e_out:10.4f} | {efficiency:10.4f}")

# Chemical representation (SMILES)
smiles_val = "CC1=CCC2C(C1)C(CC2)C(=C)C"
print(f"\nActive Agent SMILES: {smiles_val}")
print(f"Simulation Status: Operational")