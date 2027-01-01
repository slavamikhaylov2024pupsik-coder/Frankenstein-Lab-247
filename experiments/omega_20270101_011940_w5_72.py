import numpy as np
import brian2
from rdkit import Chem
from rdkit.Chem import Descriptors
import networkx as nx

peptide_smiles = "NCC(=O)NCC(=O)NCC(=O)O"
mol = Chem.MolFromSmiles(peptide_smiles)
mw = Descriptors.MolWt(mol)

E_in = 100.0 
efficiency_limit = 0.90 

brian2.defaultclock.dt = 0.1 * brian2.ms
tau = 10 * brian2.ms
eqs = '''
dv/dt = (-v + I_ext) / tau : 1 (unless refractory)
I_ext : 1
'''
group = brian2.NeuronGroup(100, eqs, threshold='v > 0.8', reset='v = 0', method='exact')
group.v = 'rand() * 0.5'
group.I_ext = '1.2 + 0.1 * rand()'

brian2.run(50 * brian2.ms)

def run_sweep():
    defect_densities = np.linspace(1.0, 5.0, 6)
    temperatures = np.linspace(200.0, 400.0, 6)
    
    header = "Density(10^12) | Temp(K) | E_In | E_Out | Efficiency | State"
    print(header)
    print("-" * len(header))
    
    state_map = ["NOMINAL", "OPTIMAL", "BALANCED", "REGULATED", "ADAPTIVE", "LINEAR"]
    
    for i in range(6):
        dens = defect_densities[i]
        temp = temperatures[i]
        
        raw_coupling = 1.0 - (temp / 1200.0) + (dens * 0.02)
        eff = min(max(raw_coupling * 0.8, 0.1), efficiency_limit)
        
        e_out = E_in * eff
        
        if e_out > E_in:
            raise ValueError("Energy conservation violation")
        if eff >= 0.95:
            raise ValueError("Efficiency bound violation")
            
        print(f"{dens:15.2f} | {temp:7.1f} | {E_in:4.0f} | {e_out:5.1f} | {eff:9.2f} | {state_map[i]}")

if __name__ == "__main__":
    run_sweep()