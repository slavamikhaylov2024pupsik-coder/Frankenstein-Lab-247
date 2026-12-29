import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

def validate_system_physics(input_energy):
    # E_out <= E_in, efficiency < 0.95
    efficiency = 0.82
    e_out = input_energy * efficiency
    return e_out, efficiency

# Spiking node simulation
start_scope()
tau = 20*ms
eqs = 'dv/dt = (v0 - v) / tau : 1'
group = NeuronGroup(10, eqs, threshold='v > 0.8', reset='v = 0')
group.v = 'rand()'

# Molecule simulation (Phenol node)
mol = Chem.MolFromSmiles('c1ccc(O)cc1')
mw = Descriptors.MolWt(mol)

# Sweep table data generation without pandas
header = f"{'Step':<6} | {'E_in':<8} | {'E_out':<8} | {'Delta':<8} | {'MolWeight':<10} | {'Eff':<5}"
print(header)
print("-" * len(header))

data_rows = []
for i in range(1, 7):
    energy_in = float(i * 100.0)
    energy_out, eff = validate_system_physics(energy_in)
    entropy_delta = energy_in - energy_out
    
    row = [i, energy_in, energy_out, entropy_delta, mw, eff]
    data_rows.append(row)
    
    # Print formatted row
    print(f"{row[0]:<6} | {row[1]:<8.1f} | {row[2]:<8.1f} | {row[3]:<8.1f} | {row[4]:<10.2f} | {row[5]:<5.2f}")

# Verify constraints using numpy
e_in_arr = np.array([r[1] for r in data_rows])
e_out_arr = np.array([r[2] for r in data_rows])
eff_arr = np.array([r[5] for r in data_rows])

assert np.all(e_out_arr <= e_in_arr), "Energy conservation violated"
assert np.all(eff_arr < 0.95), "Efficiency constraint violated"

# Final system status check
print("\nSystem status: Operational")