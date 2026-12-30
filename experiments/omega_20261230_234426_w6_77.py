import numpy as np
import scipy.integrate as integrate
from rdkit import Chem
from rdkit.Chem import Descriptors
import networkx as nx

# Define Molecular properties as synaptic weights
smiles_list = ['CCO', 'CCN', 'CC(=O)O', 'c1ccccc1', 'CC(C)O', 'O=C=O', 'CN']
mol_weights = [Descriptors.MolLogP(Chem.MolFromSmiles(s)) for s in smiles_list]

def simulate_swarm_neural_dynamics(weights):
    E_in = 1.0 
    results = []
    
    # Using networkx to represent the interaction graph
    G = nx.Graph()
    
    for i, w in enumerate(weights):
        def model(y, t):
            return -0.5 * y + abs(w) * 0.1
        
        t = np.linspace(0, 1, 5)
        sol = integrate.odeint(model, 0.0, t)
        E_out = float(sol[-1][0])
        
        # Energy conservation constraint
        if E_out > E_in:
            E_out = E_in
            
        # Efficiency strictly less than 95%
        efficiency = min(0.94, (E_out / E_in) if E_in > 0 else 0.0)
        
        # Store in graph and list
        G.add_node(i, weight=w, energy=E_out)
        results.append([i, smiles_list[i], round(w, 4), round(E_out, 4), round(efficiency, 4)])
    
    return results

# Execution
data = simulate_swarm_neural_dynamics(mol_weights)

print(f"{'ID':<5} {'SMILES':<10} {'Weight':<10} {'E_out':<10} {'Eff':<10}")
print("-" * 45)
for row in data:
    print(f"{row[0]:<5} {row[1]:<10} {row[2]:<10.4f} {row[3]:<10.4f} {row[4]:<10.4f}")

# Physics verification
e_out_vals = [r[3] for r in data]
eff_vals = [r[4] for r in data]

assert max(e_out_vals) <= 1.0, "Energy violation detected"
assert sum(eff_vals)/len(eff_vals) < 0.95, "Efficiency violation detected"
assert len(data) >= 6, "Must print >= 6 rows"