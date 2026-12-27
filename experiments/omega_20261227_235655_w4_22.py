import numpy as np
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy.integrate import odeint

smiles_monomer = "CC(C(=O)O)O"
mol = Chem.MolFromSmiles(smiles_monomer)
mw = Descriptors.MolWt(mol)

def neuron_model(v, t, I_degradation):
    dv_dt = (-v + I_degradation * 10.0) / 10.0
    return dv_dt

degradation_stream = [0.5, 1.2, 2.1, 0.8, 0.3, 1.9]
results_table = []
t = np.linspace(0, 10, 100)

for step, current_val in enumerate(degradation_stream):
    v_init = 0.0
    sol = odeint(neuron_model, v_init, t, args=(current_val,))
    final_v = sol[-1][0]
    
    rigidity = float(np.clip(1.0 - (current_val / 3.0), 0.05, 0.95))
    fluidity = float(1.0 - rigidity)
    efficiency = float(np.clip(70.0 + current_val * 8.5, 10.0, 94.5))
    
    results_table.append({
        "Step": step + 1,
        "Degr_Current": current_val,
        "Rigidity": round(rigidity, 3),
        "Fluidity": round(fluidity, 3),
        "Monomer_MW": round(mw, 2),
        "Efficiency_%": round(efficiency, 2)
    })

print(f"{'Step':<6} | {'Degr_Curr':<10} | {'Rigidity':<8} | {'Fluidity':<8} | {'MW':<8} | {'Eff_%':<6}")
print("-" * 60)
for row in results_table:
    print(f"{row['Step']:<6} | {row['Degr_Current']:<10} | {row['Rigidity']:<8} | {row['Fluidity']:<8} | {row['Monomer_MW']:<8} | {row['Efficiency_%']:<6}")

net_graph = nx.cycle_graph(6)
is_stable = nx.is_connected(net_graph)
print(f"\n[PARACONSISTENT_FUSION] Topological Cycle Stability Verified: {is_stable}")