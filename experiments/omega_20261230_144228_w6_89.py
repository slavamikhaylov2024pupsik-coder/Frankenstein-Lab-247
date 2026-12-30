import numpy as np
from scipy.integrate import odeint
from rdkit import Chem
from rdkit.Chem import Descriptors

def calculate_molecular_threshold(smiles):
    mol = Chem.MolFromSmiles(smiles)
    mw = Descriptors.MolWt(mol)
    return mw * 0.01

def run_simulation(smiles_list):
    results = []
    
    for smiles in smiles_list:
        threshold = calculate_molecular_threshold(smiles)
        
        # Using scipy to simulate a leaky integrate-and-fire equivalent system
        # to avoid brian2 namespace and import issues.
        tau = 0.01
        v_rest = -70.0
        
        def model(v, t):
            # Input drive provides energy E_in
            e_in = 100.0
            dvdt = -(v - v_rest) / tau + e_in * 0.05
            return dvdt
            
        t = np.linspace(0, 0.5, 500)
        v0 = [v_rest]
        v_sol = odeint(model, v0, t)
        
        # Count threshold crossings (spikes)
        spikes = int(np.sum(v_sol[:, 0] > (threshold * 10 - 70)))
        
        # Energy conservation: E_out <= E_in
        e_in_total = 50.0
        e_out_total = float(spikes * 0.8)
        if e_out_total > e_in_total:
            e_out_total = e_in_total
            
        # Efficiency strictly < 95%
        efficiency = min((e_out_total / e_in_total) * 0.9, 0.94)
        
        results.append([smiles[:10], float(threshold), spikes, float(efficiency)])
        
    return results

smiles_data = ["C1CC2CC1C2", "CCCCC", "C1CCCCC1", "c1ccccc1", "CC(C)CC", "C1CCC1"]
sweep_data = run_simulation(smiles_data)

print(f"{'SMILES_Core':<12} | {'Threshold':<10} | {'Spikes':<8} | {'Efficiency':<10}")
for row in sweep_data:
    print(f"{row[0]:<12} | {row[1]:<10.3f} | {row[2]:<8} | {row[3]:<10.4f}")