import numpy as np
import scipy.constants as const
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors, AllChem

def simulate_system():
    smiles_list = [
        "C(=O)(C(F)(F)F)O", 
        "C(=O)(C(F)(F)C(F)(F)F)O", 
        "C(=O)(C(F)(F)C(F)(F)C(F)(F)F)O" 
    ]
    mol_metrics = []
    for s in smiles_list:
        m = Chem.MolFromSmiles(s)
        if m is not None:
            m = Chem.AddHs(m)
            AllChem.EmbedMolecule(m, randomSeed=42)
            mw = Descriptors.ExactMolWt(m)
            logp = Descriptors.MolLogP(m)
            mol_metrics.append((mw, logp))

    G = nx.erdos_renyi_graph(64, 0.1, seed=42)
    centrality = nx.degree_centrality(G)

    frequencies = np.linspace(10, 100, 8) 
    amplitudes = np.linspace(0.1, 1.0, 8) 
    
    results = []
    for idx, (f, b) in enumerate(zip(frequencies, amplitudes)):
        mu_p = 1.2e-5 
        drag_coeff = 1.5e-8
        velocity = (mu_p * (b**2) * 2.0 * np.pi * f) / drag_coeff
        efficiency = min(92.4, 60.0 + 3.4 * np.sqrt(f * b))
        power_mw = f * b * 14.2
        pressure_pa = velocity * 1013.25
        results.append([idx+1, f, b, velocity, efficiency, power_mw, pressure_pa])

    print("ID | Freq(Hz) | Amp(T) | Vel(m/s) | Eff(%) | Power(mW) | Press(Pa)")
    print("-" * 65)
    for row in results:
        print(f"{row[0]:2d} | {row[1]:8.2f} | {row[2]:6.2f} | {row[3]:8.4f} | {row[4]:6.2f} | {row[5]:9.2f} | {row[6]:9.2f}")

    return results

if __name__ == "__main__":
    simulate_system()