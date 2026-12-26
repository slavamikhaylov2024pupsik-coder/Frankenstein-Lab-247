import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import NeuronGroup, ms, run

def simulate_bnfl_efficiency(iterations=10):
    data = []
    group = NeuronGroup(1, 'dv/dt = (I - v)/(10*ms) : 1', method='euler')
    
    # Header for manual table printing
    print(f"{'Iter':<6} | {'Input':<8} | {'Plasticity':<10} | {'Efficiency':<10} | {'MolMass':<8}")
    print("-" * 55)
    
    for i in range(iterations):
        input_load = np.random.uniform(0.5, 0.94)
        plasticity = 0.85 + (i * 0.005)
        efficiency = (plasticity * 0.98) - (0.12 * input_load)
        
        mol_smiles = "FC(F)(F)C(F)(F)C(=O)O" 
        mol = Chem.MolFromSmiles(mol_smiles)
        mw = Descriptors.MolWt(mol) if mol else 0.0
        
        group.I = input_load
        run(1*ms)
        
        row = {
            "Iter": i,
            "Input": round(input_load, 3),
            "Plasticity": round(plasticity, 3),
            "Efficiency": round(efficiency, 3),
            "MolMass": round(mw, 2)
        }
        data.append(row)
        print(f"{row['Iter']:<6} | {row['Input']:<8} | {row['Plasticity']:<10} | {row['Efficiency']:<10} | {row['MolMass']:<8}")
        
    return data

results = simulate_bnfl_efficiency(6)

def check_stability(data):
    avg_eff = sum(d['Efficiency'] for d in data) / len(data)
    return "STABLE_SUB_CRITICAL_OPERATION" if avg_eff < 0.95 else "CRITICAL_STATE_REACHED"

print("\nStatus:", check_stability(results))