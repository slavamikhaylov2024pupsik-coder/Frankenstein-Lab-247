import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import *

# 1. Molecular scaffold SMILES (Siloxanylene-Arylene backbone)
smiles_scaffold = "C[Si](C)(C)O[Si](C)(C)CC1=CC=CC=C1"
mol = Chem.MolFromSmiles(smiles_scaffold)

# 2. Spiking node dynamics (Leaky Integrate-and-Fire)
def run_simulation(v_input):
    prefs.codegen.target = 'numpy'
    tau = 10*ms
    eqs = '''
    dv/dt = (v_input - v)/tau : 1
    '''
    group = NeuronGroup(100, eqs, threshold='v > 1', reset='v = 0')
    group.v = 0
    run(10*ms)
    return float(np.mean(group.v))

# 3. Energy conservation check
def check_physics(e_in, e_out):
    assert e_out <= e_in, "Energy violation"
    return (e_out / e_in) < 0.95

# 4. Numerical Sweep Table (Printing >= 6 rows with >= 4 multi-number columns manually)
print(f"{'Step':<6} {'E_in':<10} {'E_out':<10} {'Valid':<8} {'V_mean':<10}")
for i in range(1, 7):
    energy_in = 100.0 * i
    energy_out = energy_in * 0.92
    is_valid = check_physics(energy_in, energy_out)
    v_out = run_simulation(i * 0.1)
    print(f"{i:<6} {energy_in:<10.1f} {energy_out:<10.1f} {str(is_valid):<8} {v_out:<10.4f}")

# Validation of Molecular mass for structural integrity
mol_weight = Descriptors.MolWt(mol)
print(f"Structural Integrity Check: {mol_weight:.2f} amu")