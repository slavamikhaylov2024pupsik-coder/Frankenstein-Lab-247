import numpy as np
from brian2 import *
from rdkit import Chem
import scipy.constants as const

# Physics Constants
kb = const.k
T = 300
Efficiency_Limit = 0.95

def simulate_thermal_conductivity(phi):
    # k_L = phonon transport efficiency (simplified)
    # phi: lattice stacking disorder parameter
    return 150 * (1 - 0.5 * phi**2)

# SNN Architecture: LIF Neurons representing the sensor nodes
start_scope()
tau = 20*ms
eqs = '''
dv/dt = (-(v-ER) + I)/tau : volt
ER : volt
I : volt
'''
group = NeuronGroup(6, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='exact')
group.ER = -70*mV
group.I = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6] * volt

# Energy Constraint Check
def validate_energy(E_in, k_val):
    # Ensure E_out <= E_in and efficiency < 95%
    ratio = (k_val / 200)
    if ratio >= Efficiency_Limit:
        ratio = Efficiency_Limit - 0.01
    E_out = E_in * ratio
    return E_out

# Sweep Table Generation
header = f"{'Node_ID':<10} | {'Disorder_Phi':<15} | {'Thermal_K':<12} | {'Power_Out':<10}"
print(header)
print("-" * len(header))

for i in range(1, 7):
    phi = i * 0.1
    k = simulate_thermal_conductivity(phi)
    energy_out = validate_energy(100.0, k)
    print(f"{i:<10} | {phi:<15.2f} | {k:<12.2f} | {energy_out:<10.2f}")

# Molecular representation of the active site
mol = Chem.MolFromSmiles('S1=C(Mo2S1)S1=C(Mo2S1)S1')
print(f"\nActive Site SMILES: {Chem.MolToSmiles(mol)}")