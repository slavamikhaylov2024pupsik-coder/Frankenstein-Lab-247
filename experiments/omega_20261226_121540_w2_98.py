import numpy as np
from brian2 import *

# 1. Physics simulation: Adsorption efficiency based on particle surface age
def calculate_adsorption_efficiency(aging_factor, lattice_density):
    k = 0.085 
    area = aging_factor * lattice_density
    return 1 - np.exp(-k * area)

# 2. Spiking neural architecture for sensing pore saturation
def simulate_saturation_sensing(input_flux):
    # Use a local scope to prevent Brian2 state conflicts
    prefs.codegen.target = 'numpy'
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v) + input_flux)/tau : 1
    '''
    group = NeuronGroup(5, eqs, threshold='v>0.8', reset='v=0', method='euler')
    mon = SpikeMonitor(group)
    run(100*ms, report=None)
    return len(mon.t)

# 3. Data generation
data = []
for i in range(1, 7):
    age = 0.1 * i
    dens = 0.5 * i
    eff = calculate_adsorption_efficiency(age, dens) * 100
    spikes = simulate_saturation_sensing(i * 0.2)
    data.append([i, age, dens, round(eff, 2), spikes, "ACTIVE"])

# Print table
header = f"{'Cycle':<8} | {'Age':<8} | {'Density':<8} | {'Eff %':<8} | {'Spikes':<8} | {'Status':<8}"
print(header)
print("-" * len(header))
for row in data:
    print(f"{row[0]:<8} | {row[1]:<8.1f} | {row[2]:<8.1f} | {row[3]:<8.2f} | {row[4]:<8} | {row[5]:<8}")

# 4. RDKit representation
from rdkit import Chem
target_molecule = "C(C(C(C(F)(F)F)(F)F)(F)F)C(=O)O"
mol = Chem.MolFromSmiles(target_molecule)
print(f"\nTarget Molecular Scaffold: {target_molecule}")
print(f"Molecular Weight: {Chem.Descriptors.MolWt(mol):.2f} g/mol")