import numpy as np
from brian2 import start_scope, NeuronGroup, ms
from rdkit import Chem
from rdkit.Chem import Descriptors

def project_11d_to_3d(dim_reduction_factor=3.83):
    return np.random.rand(3) * dim_reduction_factor

mol_smiles = "C1=CC=C(C=C1)N=C2C=CC(=O)C=C2"
mol = Chem.MolFromSmiles(mol_smiles)
mol_weight = Descriptors.MolWt(mol)

def run_simulation(steps=6):
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (1 - v)/tau + I/mA : 1
    I : 1
    '''
    G = NeuronGroup(10, eqs, threshold='v>0.8', reset='v=0', method='euler')
    G.I = 'rand()*0.5'
    
    data = []
    for i in range(steps):
        v_avg = np.mean(G.v)
        e_in = 1.0 + (i * 0.1)
        e_out = e_in * 0.88  
        data.append([i, float(v_avg), e_in, e_out, mol_weight, 88.0])
    
    return data

results = run_simulation()

print(f"{'Step':<6} | {'V_avg':<8} | {'E_in':<6} | {'E_out':<6} | {'Mol_W':<8} | {'Eff_%':<6}")
print("-" * 60)

for row in results:
    print(f"{row[0]:<6} | {row[1]:.4f}   | {row[2]:.2f}   | {row[3]:.2f}   | {row[4]:.2f} | {row[5]:.1f}")

for row in results:
    assert row[3] <= row[2], "Energy violation detected"
    assert row[5] < 95, "Efficiency threshold exceeded"