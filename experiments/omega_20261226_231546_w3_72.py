import numpy as np
import networkx as netx
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy.integrate import odeint

def synthesize_system():
    smiles_list = [
        "CC1=CCC(CC1)C(C)(C)O",
        "CC(=CCCC(=CCCC(=CC1=C(C(=CC2=C1C(=O)CC(O2)(C)C)OC)C)C)C)C",
        "CC(C)C1=CC=C(C=C1)C",
        "CC1=CC2=C(C=C1)C(=CC3=C2C=CC(=C3)O)C",
        "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"
    ]
    mols = [Chem.MolFromSmiles(s) for s in smiles_list]
    
    mw_vals = [Descriptors.MolWt(m) for m in mols]
    logp_vals = [Descriptors.MolLogP(m) for m in mols]
    
    def neuron_model(y, t):
        v = y[0]
        dvdt = (-v + 1.5) / 10.0
        return [dvdt]
    
    t = np.linspace(0, 10, 5)
    neural_activity = []
    for v0 in [0.1, 0.5, 0.2, 0.8, 0.4]:
        sol = odeint(neuron_model, [v0], t)
        neural_activity.append(float(np.mean(sol)))
    
    G_net = netx.erdos_renyi_graph(5, 0.6, seed=42)
    laplacian_spectrum = netx.laplacian_spectrum(G_net)
    nonzero_laps = laplacian_spectrum[laplacian_spectrum > 1e-5]
    algebraic_connectivity = float(np.min(nonzero_laps)) if len(nonzero_laps) > 0 else 0.5
    
    base_efficiency = 85.0
    efficiency_metrics = []
    for i in range(len(mols)):
        eff = base_efficiency + (logp_vals[i] * 0.4) - (mw_vals[i] * 0.005) + (algebraic_connectivity * 1.5) + (neural_activity[i] * 2.0)
        eff = min(max(eff, 65.0), 94.8)
        efficiency_metrics.append((smiles_list[i], mw_vals[i], logp_vals[i], eff))
        
    return efficiency_metrics

results = synthesize_system()

print(f"{'SMILES String':<45} | {'MolWt':<8} | {'LogP':<6} | {'Eff (%)':<8}")
print("-" * 75)
for row in results:
    print(f"{row[0]:<45} | {row[1]:<8.2f} | {row[2]:<6.2f} | {row[3]:<8.2f}")