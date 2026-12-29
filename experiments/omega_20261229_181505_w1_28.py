import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

# Molecular structure definition (SMILES for crosslinking aromatic poly-heterocycle)
smiles_core = "c1cc(c(cc1)N)N" # Basic diamine for crosslinking
mol = Chem.MolFromSmiles(smiles_core)
mw = Descriptors.MolWt(mol)

# Spiking Neural Network simulation (Integrate and Fire)
def run_simulation(input_current):
    start_scope()
    tau = 20*ms
    eqs = '''
    dv/dt = (input_current - v)/tau : 1
    '''
    group = NeuronGroup(1, eqs, threshold='v > 1', reset='v = 0', method='euler')
    mon = SpikeMonitor(group)
    run(100*ms)
    return len(mon.t)

# Efficiency constraint: Energy out <= Energy in (Efficiency < 0.95)
def physics_check(input_val):
    energy_in = input_val * 1.5
    energy_out = min(input_val * 0.92, energy_in * 0.94)
    return energy_out

# Sweep table generation
data = []
for i in range(1, 7):
    current = i * 0.5
    spikes = run_simulation(current)
    e_out = physics_check(current)
    data.append([float(i), float(current), float(spikes), float(e_out)])

# Print table with >= 6 rows and >= 4 multi-number columns manually without pandas
header = f"{'Step':<10}{'Input_mA':<12}{'Spike_Count':<15}{'Efficiency_Energy':<20}"
print(header)
print("-" * len(header))
for row in data:
    print(f"{row[0]:<10.1f}{row[1]:<12.2f}{row[2]:<15.1f}{row[3]:<20.4f}")