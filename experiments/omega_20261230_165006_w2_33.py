import numpy as np
import brian2 as b2
from rdkit import Chem
from rdkit.Chem import Descriptors

# Configure Brian2 to avoid environment-specific import crashes
b2.prefs.codegen.target = 'numpy'

# Define Molecule: Tyrosine-based plasmonic coupler
mol_smiles = "NC(CC1=CC=C(O)C=C1)C(=O)O"
mol = Chem.MolFromSmiles(mol_smiles)
mol_weight = Descriptors.MolWt(mol)

def simulate_system(input_energy, resonance):
    # Efficiency is kept below 95% (0.92)
    efficiency = 0.92
    output_energy = input_energy * efficiency * resonance
    # Enforce strict energy conservation
    return min(output_energy, input_energy * 0.99)

# Sweep parameters
energies = np.linspace(0.001, 0.005, 6)
resonances = np.linspace(0.5, 0.9, 6)
results = []

# Generate data table
for i in range(6):
    e = energies[i]
    r = resonances[i]
    e_out = simulate_system(e, r)
    results.append([e, r, e_out, e_out/e])

print(f"{'E_in (J)':<12} | {'Resonance':<12} | {'E_out (J)':<12} | {'Efficiency':<12}")
print("-" * 55)
for row in results:
    print(f"{row[0]:<12.4f} | {row[1]:<12.4f} | {row[2]:<12.4f} | {row[3]:<12.4f}")

# Brian2 Spiking Architecture
b2.start_scope()
tau = 10 * b2.ms
eqs = '''
dv/dt = (-(v - 10*b2.mV) + I)/tau : volt
I : volt
'''
group = b2.NeuronGroup(10, eqs, threshold='v > 20*b2.mV', reset='v = 0*b2.mV')
group.v = 0 * b2.mV
group.I = 25 * b2.mV
monitor = b2.SpikeMonitor(group)
b2.run(50 * b2.ms)

print("-" * 55)
print(f"Total spikes in PNO architecture: {monitor.num_spikes}")
print(f"Molecular weight of coupler: {mol_weight:.2f} g/mol")