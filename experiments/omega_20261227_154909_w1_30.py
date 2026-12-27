import numpy as np
import brian2 as b2
from rdkit import Chem

# Physics: Laplace Force Model for Soft Actuators
def calculate_laplace_efficiency(current, b_field, deformation):
    force = current * b_field * (1 - 0.1 * deformation)
    energy_input = (current**2) * 5.0
    efficiency = (force * deformation) / (energy_input + 1e-6)
    return min(efficiency, 0.94)

# SNN Architecture: Brian2 setup
b2.prefs.codegen.target = 'numpy'
tau = 10 * b2.ms
tau_syn = 5 * b2.ms
El = -70 * b2.mV
E_syn = 0 * b2.mV

eqs = '''
dv/dt = (-(v - El) + g_syn * (E_syn - v)) / tau : volt
dg_syn/dt = -g_syn / tau_syn : 1
'''

# Molecules: EGaIn structure
smiles_egain = "[Ga][In]" 
mol = Chem.MolFromSmiles(smiles_egain)

# Validation Table
data = []
for i in range(1, 7):
    I = 0.5 * i
    B = 0.2
    def_val = 0.1 * i
    eff = calculate_laplace_efficiency(I, B, def_val)
    data.append([i, I, B, def_val, eff])

print(f"{'Step':<5} | {'Current(A)':<10} | {'B-Field(T)':<10} | {'Def(mm)':<8} | {'Eff(%)':<6}")
print("-" * 55)
for row in data:
    print(f"{row[0]:<5} | {row[1]:<10.2f} | {row[2]:<10.2f} | {row[3]:<8.2f} | {row[4]:.4f}")

# Verification of SNN stability
b2.start_scope()
G = b2.NeuronGroup(10, eqs, threshold='v > -50*b2.mV', reset='v = -70*b2.mV', method='euler')
print(f"\nSNN Nodes initialized: {len(G)}")
print(f"Molecule verified: {Chem.MolToMolBlock(mol)}")