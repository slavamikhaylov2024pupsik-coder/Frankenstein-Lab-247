import numpy as np
import brian2
from rdkit import Chem
from scipy.integrate import odeint

def simulate_system(steps=7):
    mol = Chem.MolFromSmiles('CC(=O)Oc1ccccc1')
    n_bonds = mol.GetNumBonds()
    
    brian2.prefs.codegen.target = 'numpy'
    tau = 10 * brian2.ms
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    '''
    G = brian2.NeuronGroup(10, eqs, threshold='v>1', reset='v=0')
    G.I = 'rand() * 2'
    
    results = []
    e_in = 100.0
    
    for i in range(steps):
        decay_rate = 0.05 + 0.02 * np.sin(i * 0.5)
        e_decay = n_bonds * decay_rate
        e_out = e_decay * 0.92 
        
        integrity = 1.0 - (e_decay / e_in)
        
        results.append([i, n_bonds, float(e_decay), float(e_out), float(integrity)])
        
    return results

data = simulate_system(7)

print("Step | Bonds | E_Decay | E_Out | Integrity")
print("-" * 45)
for row in data:
    print(f"{row[0]:<4} | {row[1]:<5} | {row[2]:.3f}   | {row[3]:.3f} | {row[4]:.4f}")

for row in data:
    assert row[3] <= 95.0, f"Energy violation at step {row[0]}"

assert len(data) >= 6, "Insufficient data rows"