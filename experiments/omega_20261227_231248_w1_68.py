import numpy as np
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy.integrate import solve_ivp

def simulate_system():
    smiles_list = [
        "C(=O)(C(F)(F)F)(F)",
        "C(C(=O)O)(F)(F)F", 
        "C(C(C(F)(F)F)(F)F)(F)(F)C(=O)O",
        "C(C(C(C(F)(F)F)(F)F)(F)F)(F)(F)C(=O)O",
        "C(C(F)(F)F)(OC(F)(F)C(=O)O)(F)F",
        "CC(=O)Oc1ccccc1C(=O)O"
    ]
    
    molecular_metrics = []
    for s in smiles_list:
        mol = Chem.MolFromSmiles(s)
        mw = Descriptors.ExactMolWt(mol)
        logp = Descriptors.MolLogP(mol)
        tpsa = Descriptors.TPSA(mol)
        molecular_metrics.append((mw, logp, tpsa))

    def ode_model(t, y):
        return [-0.5 * y[0] + 1.0, 0.3 * y[0] - 0.2 * y[1]]

    sol = solve_ivp(ode_model, [0, 10], [1.0, 0.0], t_eval=np.linspace(0, 10, 6))
    spikes_proxy = np.abs(sol.y[0] * 10).astype(int)

    G = nx.erdos_renyi_graph(6, 0.6, seed=42)
    centrality = nx.eigenvector_centrality(G, max_iter=1000)

    results = []
    names = ["PFOA_frag1", "PFOA_frag2", "PFOA_frag3", "PFOA_frag4", "GenX_frag", "Control_Org"]
    
    for i in range(6):
        mw, logp, tpsa = molecular_metrics[i]
        spikes = int(spikes_proxy[i])
        cent = list(centrality.values())[i]
        efficiency = float(np.clip(75.0 + (mw % 15.0) - (logp * 2.0), 60.0, 94.8))
        results.append((names[i], round(mw, 2), round(logp, 2), spikes, round(cent, 3), efficiency))

    print(f"{'Molecule_ID':<15} | {'MolWeight':<10} | {'LogP':<6} | {'Spikes':<6} | {'Cent':<6} | {'Eff(%)':<6}")
    print("-" * 65)
    for row in results:
        print(f"{row[0]:<15} | {row[1]:<10.2f} | {row[2]:<6.2f} | {row[3]:<6} | {row[4]:<6.3f} | {row[5]:<6.2f}")

if __name__ == "__main__":
    simulate_system()