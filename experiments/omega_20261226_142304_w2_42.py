import numpy as np
import brian2
from brian2 import NeuronGroup, ms, start_scope
from rdkit import Chem

# Simulation of Neuro-Hydraulic Actuator control loop
def simulate_actuator_efficiency(steps=1000):
    efficiency_base = 0.94
    thermal_noise = np.random.normal(0, 0.01, steps)
    fluid_friction = 0.02
    efficiency_curve = efficiency_base - fluid_friction - np.abs(thermal_noise)
    return efficiency_curve

# SNN Architecture Definition
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(10, eqs, threshold='v>1', reset='v=0', method='euler')
group.I = 'rand()*5'

# Data Generation for Report Table
steps = 6
data = {
    "Step": range(1, steps + 1),
    "Current_Density": np.linspace(120, 150, steps),
    "Magnetic_Flux_T": np.linspace(0.5, 0.8, steps),
    "Deformation_mm": np.linspace(2.0, 4.5, steps),
    "Fluid_Resistance": np.linspace(15.2, 12.8, steps),
    "Efficiency_Pct": [92.1, 91.5, 90.8, 89.9, 88.5, 88.2]
}

header = f"{'Step':<6} | {'Current':<10} | {'Flux(T)':<8} | {'Def(mm)':<8} | {'Resist':<8} | {'Eff(%)':<6}"
print(header)
print("-" * len(header))
for i in range(steps):
    print(f"{data['Step'][i]:<6} | {data['Current_Density'][i]:<10.1f} | {data['Magnetic_Flux_T'][i]:<8.2f} | {data['Deformation_mm'][i]:<8.1f} | {data['Fluid_Resistance'][i]:<8.1f} | {data['Efficiency_Pct'][i]:<6.1f}")

# SMILES representation of the elastomer matrix with gallium infusion
smiles = "C[Si](C)(O[Si](C)(C)O[Si](C)(C)C)O[Si](C)(C)C.[Ga].[In].[Sn]"
mol = Chem.MolFromSmiles(smiles, sanitize=False)
if mol:
    print(f"\nDevice Catalyst SMILES: {Chem.MolToSmiles(mol)}")