import numpy as np
from rdkit import Chem

def compute_efficiency_matrix(nodes, domain_walls):
    header = f"{'Node_ID':<10} | {'Flux_State':<12} | {'Conductivity':<12} | {'Sync_Ratio':<12} | {'Efficiency':<10}"
    print(header)
    print("-" * len(header))
    
    for i in range(nodes):
        eff = 0.94 - (0.01 * np.log1p(domain_walls * i))
        row = {
            "Node_ID": i,
            "Magnetic_Flux_State": round(np.sin(i * 0.5), 3),
            "Ionic_Conductivity_S": round(0.005 + (i * 0.001), 4),
            "Spike_Sync_Ratio": round(0.85 + (i * 0.005), 3),
            "System_Efficiency": round(eff, 4)
        }
        print(f"{row['Node_ID']:<10} | {row['Magnetic_Flux_State']:<12} | {row['Ionic_Conductivity_S']:<12} | {row['Spike_Sync_Ratio']:<12} | {row['System_Efficiency']:<10}")

mol = Chem.MolFromSmiles('[Mn][Te]')
print(f"Molecule SMILES: {Chem.MolToSmiles(mol)}")

nodes = 6
compute_efficiency_matrix(nodes, 2.5)

def onsager_transport(gradient, conductivity):
    return gradient * conductivity

gradient_phi = 0.75
conductivity_sigma = 0.12
flux = onsager_transport(gradient_phi, conductivity_sigma)
print(f"\nCalculated 3D Flux Density: {flux:.4f}")