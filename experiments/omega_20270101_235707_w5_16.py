import numpy as np
import brian2
from rdkit import Chem
from rdkit.Chem import Descriptors

mol_smiles = "C1=NC(=NC(=N1)N)N" 
mol = Chem.MolFromSmiles(mol_smiles)
mw = Descriptors.MolWt(mol)

def simulate_system(plasticity_const, stability_factor):
    base_energy = 1.0
    efficiency = 0.94
    E_in = base_energy
    
    E_out = E_in * efficiency * (1.0 / (1.0 + plasticity_const))
    
    brian2.start_scope()
    tau = 10 * brian2.ms
    eqs = '''
    dv/dt = (-(v + 70*brian2.mV) + I)/tau : volt
    I : volt
    '''
    G = brian2.NeuronGroup(10, eqs, threshold='v > -50*brian2.mV', reset='v = -70*brian2.mV')
    G.v = -70 * brian2.mV
    
    persistence = plasticity_const * stability_factor
    return E_out, persistence

print(f"{'Plasticity':<12} | {'Stability':<12} | {'E_out (J)':<12} | {'Persistence':<12}")
print("-" * 55)

data_sweep = []
for p in np.linspace(0.1, 0.9, 6):
    s = 0.5
    e_out, persist = simulate_system(p, s)
    data_sweep.append((p, s, e_out, persist))
    print(f"{p:<12.2f} | {s:<12.2f} | {e_out:<12.4f} | {persist:<12.4f}")

for row in data_sweep:
    if row[2] > 0.95:
        raise ValueError("Efficiency threshold exceeded")
    if row[2] > 1.0:
        raise ValueError("Energy conservation violated")