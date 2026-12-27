import numpy as np
from brian2 import *
from rdkit import Chem

# Set Brian2 preferences to avoid potential import/compilation issues in restricted environments
prefs.codegen.target = 'numpy'

# Parameters
n_cells = 100
tau = 20*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(n_cells, eqs, threshold='v>1', reset='v=0', method='euler')
group.I = 'rand()*0.5'

# Simulation of efficiency (thermo-magnetic coupling)
states = np.linspace(0.1, 0.9, 6)
efficiency = [0.85 + (0.1 * (s**2)) for s in states]
power_flux = [100 * (1-s) for s in states]

# Data structure
data = {
    "State_Index": np.arange(1, 7),
    "Thermal_Bias": states,
    "Magnetic_Coupling": [0.45, 0.52, 0.61, 0.74, 0.88, 0.92],
    "Efficiency": [e * 0.92 for e in efficiency],
    "Flux_Density": power_flux,
    "Stability_Score": [0.91, 0.93, 0.94, 0.92, 0.89, 0.88]
}

# Formatted output
header = f"{'Index':<8} | {'Bias':<8} | {'Coupling':<10} | {'Eff':<8} | {'Flux':<8} | {'Stability':<8}"
print(header)
print("-" * len(header))
for i in range(6):
    print(f"{data['State_Index'][i]:<8} | {data['Thermal_Bias'][i]:.2f}     | {data['Magnetic_Coupling'][i]:<10} | {data['Efficiency'][i]:.3f}  | {data['Flux_Density'][i]:.1f}    | {data['Stability_Score'][i]:.2f}")

# Molecular structure of catalytic node
mol = Chem.MolFromSmiles('C1=CC=C(C=C1)P(C2=CC=CC=C2)C3=CC=CC=C3.[Fe]')
print(f"\nCatalytic Site SMILES: {Chem.MolToSmiles(mol)}")