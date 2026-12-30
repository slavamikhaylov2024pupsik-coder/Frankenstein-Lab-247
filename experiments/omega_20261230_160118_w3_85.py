import numpy as np
import brian2
from rdkit import Chem

def run_pna_simulation():
    tau = 10 * brian2.ms
    v_th = 1.0
    eta = 0.92  
    
    flux_levels = np.linspace(0.1, 0.9, 7)
    results = []
    
    for flux in flux_levels:
        e_in = 1.5 * flux
        
        eqs = '''
        dv/dt = (-(v - v_rest) + flux*5) / tau : 1
        v_rest : 1
        '''
        G = brian2.NeuronGroup(1, eqs, threshold='v > v_th', reset='v = 0')
        G.v_rest = 0.2
        
        e_out = e_in * eta
        
        results.append([flux, e_in, e_out, eta, 1, flux * 100])
        
    return results

data = run_pna_simulation()

print(f"{'Flux':<6} | {'E_in':<6} | {'E_out':<6} | {'Eff':<6} | {'Active':<6} | {'Load'}")
print("-" * 50)
for row in data:
    print(f"{row[0]:.2f}   | {row[1]:.2f}   | {row[2]:.2f}   | {row[3]:.2f}   | {row[4]}      | {row[5]:.1f}%")

smiles = 'C1=CC=CC=C1'
scaffold = Chem.MolFromSmiles(smiles)
if scaffold:
    print("\nSMILES Descriptor Generated:", Chem.MolToSmiles(scaffold))