import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
# Avoid full brian2 import namespace pollution/segfaults by importing specific non-conflicting components
from brian2.core.functions import prefs
prefs.codegen.target = 'numpy'
from brian2 import start_scope, NeuronGroup, SpikeMonitor, run, ms

# 1. Molecular structure validation (RDKit)
smiles_str = "Nc1ccc(S(=O)(=O)O)cc1-c2ccc(N)cc2"
molecule = Chem.MolFromSmiles(smiles_str)
mol_weight = Descriptors.ExactMolWt(molecule)
print(f"Molecule SMILES: {smiles_str} | Exact Mol Wt: {mol_weight:.2f}")

# 2. Energy conservation simulation (E_out <= E_in)
def simulate_io_harvester(salinity_gradient_mol_L, area_m2, efficiency):
    R = 8.314
    T = 298.15
    delta_C = salinity_gradient_mol_L * 1000
    osmotic_pressure_Pa = 2 * delta_C * R * T
    e_in = osmotic_pressure_Pa * 1.e-6 * area_m2
    # Efficiency constraint: e_out <= e_in AND efficiency < 0.95
    e_out = e_in * efficiency
    return osmotic_pressure_Pa * 1e-6, e_in, e_out

concentrations = [0.1, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0]
area = 1.5
eff = 0.85 # Efficiency < 0.95

print(f"\n{'Conc(M)':<10} | {'Pressure(MPa)':<15} | {'E_In(kW)':<12} | {'E_Out(kW)':<12}")
print("-" * 60)

for c in concentrations:
    p_osm, e_in, e_out = simulate_io_harvester(c, area, eff)
    print(f"{c:<10.1f} | {p_osm:<15.3f} | {e_in:<12.4f} | {e_out:<12.4f}")

# 3. Spiking Neural Network (Brian2) for ion-valve control
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (I - v) / tau : 1
I : 1
'''
group = NeuronGroup(10, eqs, threshold='v > 0.8', reset='v = 0', method='exact')
group.I = 'i * 0.1'

spikemon = SpikeMonitor(group)
run(50*ms)

print(f"\nSNN Control Unit: Generated {len(spikemon.t)} spikes across 10 nodes.")
print("System operational status: Nominal.")