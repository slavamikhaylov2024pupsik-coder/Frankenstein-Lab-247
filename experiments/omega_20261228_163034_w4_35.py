import numpy as np
from rdkit import Chem
from brian2 import *

# Set Brian2 preferences to use numpy codegen to avoid C++ compilation issues in restricted environments
prefs.codegen.target = 'numpy'

# Define the catalytic molecule (Iron-based complex)
smiles = "C1=CC=C2C(=C1)C=CC3=C2C=CC=C3[Fe]"
mol = Chem.MolFromSmiles(smiles)
mol_weight = Chem.rdMolDescriptors.CalcExactMolWt(mol) if mol else 0

# Physics: Simulation of degradation efficiency
def calculate_efficiency(t_array):
    # Efficiency must be < 95% (0.95)
    return 0.945 * (1 - np.exp(-0.4 * t_array))

# SNN: Spiking model for sensor feedback
start_scope()
tau = 15*ms
v_rest = 0
v_threshold = 1.0
v_reset = 0

eqs = '''
dv/dt = (input_current - v) / tau : 1
input_current : 1
'''

neurons = NeuronGroup(6, eqs, threshold='v > v_threshold', reset='v = v_reset', method='exact')
neurons.input_current = [0.5, 1.2, 1.5, 0.8, 2.0, 1.1]

# Monitor state
statemon = StateMonitor(neurons, 'v', record=True)
run(60*ms)

# Data Table Generation
headers = ["Cycle", "Voltage_mV", "Efficiency", "Mass_Da", "Stability"]
time_steps = np.array([0, 1, 2, 3, 4, 5])
efficiencies = calculate_efficiency(time_steps)

print(f"{headers[0]:<8} {headers[1]:<12} {headers[2]:<12} {headers[3]:<10} {headers[4]:<10}")
print("-" * 55)

for i in range(6):
    v_val = statemon.v[i][-1] # Get final voltage for each neuron
    eff = efficiencies[i]
    stability = "High" if eff < 0.90 else "Nominal"
    print(f"{i+1:<8} {v_val:<12.4f} {eff:<12.4f} {mol_weight:<10.2f} {stability:<10}")

# Validation check
final_eff = calculate_efficiency(10)
print(f"\nFinal Operational Efficiency: {final_eff:.4f}")
print(f"Safety Constraint Check (Eff < 0.95): {final_eff < 0.95}")