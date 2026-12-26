import numpy as np
from scipy.spatial.distance import pdist, squareform
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors

# 1. Molecular & Chemical Field Validation (RDKit)
smiles_list = [
    "CCCCCCCCCC(=O)O",      # Decanoic acid
    "CCCCCCCCCCCC(=O)O",    # Lauric acid
    "CCCCCCCCCCCCCC(=O)O",  # Myristic acid
    "CCCCCCCCCCCCCCCC(=O)O",# Palmitic acid
    "CCCCCCCCCCCCCCCCCC(=O)O", # Stearic acid
    "CCCCCCCCC=CCCCCCCCC(=O)O", # Oleic acid
    "CCCCCCCC=CCCCCCCCC(=O)O"   # Palmitoleic acid
]

def analyze_molecules(smiles_strings):
    data = []
    mols = []
    
    for smi in smiles_strings:
        mol = Chem.MolFromSmiles(smi)
        if mol:
            mw = Descriptors.MolWt(mol)
            logp = Descriptors.MolLogP(mol)
            hbd = Descriptors.NumHDonors(mol)
            hba = Descriptors.NumHAcceptors(mol)
            data.append([mw, logp, hbd, hba])
            mols.append(mol)
            
    features = np.array(data)
    
    # Normalize features for distance calculation
    means = np.mean(features, axis=0)
    stds = np.std(features, axis=0)
    norm_features = (features - means) / stds
    
    # Calculate Euclidean distances in descriptor space
    dist_matrix = squareform(pdist(norm_features))
    
    # Build a similarity network using NetworkX
    # Threshold distance to create edges
    G = nx.Graph()
    for i in range(len(smiles_strings)):
        G.add_node(i, smiles=smiles_strings[i])
        
    threshold = 1.5
    for i in range(len(dist_matrix)):
        for j in range(i + 1, len(dist_matrix)):
            if dist_matrix[i, j] < threshold:
                G.add_edge(i, j, weight=1/dist_matrix[i, j])
                
    # Calculate PageRank as a proxy for "structural centrality" in the set
    pagerank = nx.pagerank(G, weight='weight')
    
    # Prepare Table Output
    print(f"{'ID':<4} | {'SMILES':<25} | {'MolWt':<8} | {'LogP':<6} | {'Centrality':<10}")
    print("-" * 65)
    
    results = []
    for i, smi in enumerate(smiles_strings):
        row = {
            "ID": i,
            "SMILES": smi[:22] + "..." if len(smi) > 22 else smi,
            "MW": round(features[i, 0], 2),
            "LogP": round(features[i, 1], 2),
            "Rank": round(pagerank[i], 4)
        }
        results.append(row)
        print(f"{row['ID']:<4} | {row['SMILES']:<25} | {row['MW']:<8} | {row['LogP']:<6} | {row['Rank']:<10}")

    return results

if __name__ == "__main__":
    # Execute simulation
    analysis_results = analyze_molecules(smiles_list)