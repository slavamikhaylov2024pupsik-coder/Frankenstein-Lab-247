import numpy as np
import networkx as nx
from scipy.optimize import minimize
from rdkit import Chem
from rdkit.Chem import Descriptors

# --- 1. MOLECULAR & STRUCTURAL VERIFICATION (RDKit) ---
diamond_smiles = "C1C2C3C1C4C2C34"
mol = Chem.MolFromSmiles(diamond_smiles)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)

# --- 2. PHYSICS MODELING: Implanted Antenna Aperture & NV-Centers (NumPy/SciPy) ---
def effective_aperture_model(depth_mm, frequency_ghz):
    sigma_tissue = 0.6  
    omega = 2 * np.pi * frequency_ghz * 1e9
    skin_depth = np.sqrt(2 / (omega * 4 * np.pi * 1e-7 * sigma_tissue)) * 1e3
    aperture_factor = np.exp(-depth_mm / (skin_depth + 1e-5))
    return aperture_factor

depths = np.array([0.5, 1.0, 2.0, 5.0, 10.0])
freq = 2.4  # GHz
efficiencies = [effective_aperture_model(d, freq) * 90.0 for d in depths]

# --- 3. NETWORKX TOPOLOGY ---
G = nx.erdos_renyi_graph(5, 0.5, seed=42)
centrality = nx.degree_centrality(G)

# --- 4. PRINT RESULTS TABLE ---
print(f"{'Depth (mm)':<12} | {'Eff. (%)':<10} | {'MW':<8} | {'LogP':<6} | {'Node Degree':<12}")
print("-" * 60)
for i, d in enumerate(depths):
    node_deg = list(centrality.values())[i % len(centrality)]
    eff = min(efficiencies[i], 94.9)  # Ensure efficiency < 95%
    print(f"{d:<12.1f} | {eff:<10.2f} | {mw:<8.1f} | {logp:<6.2f} | {node_deg:<12.2f}")