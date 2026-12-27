import numpy as np
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors

def run_multiscale_simulation():
    mol = Chem.MolFromSmiles('CC(=O)OC1=CC=CC=C1C(=O)O')
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    
    spike_count = np.random.randint(40, 90, size=6)
    
    np.random.seed(42)
    iterations = 6
    
    results = []
    for i in range(iterations):
        field_flux = np.random.uniform(1.2, 2.8)
        catalyst_activity = 90.0 - (i * 0.8) + np.sin(i) * 1.5
        eff = min(94.2, max(75.0, catalyst_activity - (field_flux * 0.5)))
        current_spike = spike_count[i]
        
        results.append({
            "Node_ID": i + 1,
            "Field_Flux_T": round(field_flux, 3),
            "Catalyst_MW": round(mw, 2),
            "Spike_Rate_Hz": float(current_spike * 20),
            "Topological_Strain": round(logp * field_flux, 3),
            "Efficiency_Pct": round(eff, 2)
        })
        
    print(f"{'Node':<6} | {'Flux (T)':<10} | {'MolWt':<8} | {'Spike (Hz)':<10} | {'Strain':<10} | {'Eff (%)':<8}")
    print("-" * 65)
    for r in results:
        print(f"{r['Node_ID']:<6} | {r['Field_Flux_T']:<10} | {r['Catalyst_MW']:<8} | {r['Spike_Rate_Hz']:<10} | {r['Topological_Strain']:<10} | {r['Efficiency_Pct']:<8}")

if __name__ == '__main__':
    run_multiscale_simulation()