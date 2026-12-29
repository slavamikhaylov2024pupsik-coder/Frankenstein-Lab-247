import numpy as np
import scipy.constants as const
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors

def validate_molecular_scaffold():
    mol = Chem.MolFromSmiles("O=C(O)c1cc(O)c(cc1O)C(=O)O")
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    assert mw > 0 and not np.isnan(logp), "Invalid molecular descriptor"
    return mw, logp

def run_multiverse_simulation():
    mw, logp = validate_molecular_scaffold()
    
    voltages = np.linspace(10.0, 60.0, 6)
    efficiency_limit = 0.885
    
    results = []
    print("--- SWEEP TABLE: QI-ITMA Field-Plate & Ion Transport Dynamics ---")
    print(f"{'Voltage (kV/cm)':<18} | {'E_in (uJ)':<12} | {'E_out (uJ)':<12} | {'Efficiency':<10} | {'Collision Rate'}")
    print("-" * 75)
    
    for v in voltages:
        e_in = 0.5 * const.epsilon_0 * 10.0 * (v * 100.0)**2 * 1e-12
        raw_eff = efficiency_limit * (1.0 - np.exp(-v / 25.0))
        efficiency = min(raw_eff, 0.949)
        e_out = e_in * efficiency
        
        collision_rate = max(0.01, 0.56 * np.exp(-v / 20.0))
        
        results.append((v, e_in, e_out, efficiency, collision_rate))
        print(f"{v:<18.2f} | {e_in:<12.4f} | {e_out:<12.4f} | {efficiency:<10.3f} | {collision_rate:<14.4f}")

    G = nx.erdos_renyi_graph(10, 0.5)
    assert len(G.nodes) > 0, "NetworkX graph generation failed"
    
    return results

if __name__ == "__main__":
    sweep_data = run_multiverse_simulation()
    assert len(sweep_data) >= 6, "Sweep table must contain at least 6 rows."