import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

# Molecular structure: N-isopropylacrylamide unit (SMILES)
nipa_smiles = "CC(C(=O)NC(C)C)C"
mol = Chem.MolFromSmiles(nipa_smiles)
mw = Descriptors.MolWt(mol)

def simulate_boc_mechanism(v_in_range):
    # E_out = efficiency * E_in (Energy conservation)
    efficiency = 0.88
    results = []
    
    # Spiking neural architecture (Brian2)
    tau = 10*ms
    eqs = '''
    dv/dt = (v_in - v) / tau : volt
    '''
    
    for v_in in v_in_range:
        # Energy calculation
        e_in = v_in**2
        e_out = e_in * efficiency
        
        # Neural response simulation
        group = NeuronGroup(1, eqs, threshold='v > 0.5*volt', reset='v = 0*volt', method='euler')
        group.v = 0*volt
        run(10*ms)
        
        results.append([v_in, e_in, e_out, efficiency, mw, group.v[0]])
    return results

# Sweep parameters
v_sweep = np.linspace(0.1, 1.0, 6)
data = simulate_boc_mechanism(v_sweep)

print(f"{'V_in':>8} | {'E_in':>8} | {'E_out':>8} | {'Eff':>8} | {'MolWt':>8} | {'V_final':>8}")
print("-" * 65)
for row in data:
    print(f"{row[0]:8.2f} | {row[1]:8.2f} | {row[2]:8.2f} | {row[3]:8.2f} | {row[4]:8.2f} | {row[5]:8.2f}")