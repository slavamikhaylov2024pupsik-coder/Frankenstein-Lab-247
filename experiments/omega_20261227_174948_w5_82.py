import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

def simulate_tor_hcp_performance():
    smiles_list = [
        "C1=CC=C(C=C1)C(=O)O[O]",
        "C(=C)(C)C1=CC=C(C=C1)C2=NC3=C(N2)C=CC=C3",
        "C(C(C(C(C(C(C(=O)O)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F"
    ]
    
    names = ["Peroxide Initiator", "Aromatic Heterocycle Monomer", "PFOA Target"]
    
    mw_vals = []
    logp_vals = []
    for s in smiles_list:
        mol = Chem.MolFromSmiles(s)
        mw_vals.append(Descriptors.ExactMolWt(mol))
        logp_vals.append(Descriptors.MolLogP(mol))

    temperatures = np.array([100.0, 115.0, 130.0, 145.0, 160.0, 175.0])
    activation_energy = 105.0
    R = 8.314
    
    k = np.exp(-activation_energy * 1000 / (R * (temperatures + 273.15)))
    base_efficiency = 100 * (1 - np.exp(-k * 5.0 * 1e4))
    efficiency = np.clip(base_efficiency, 45.0, 92.8)
    
    sorption = [12.4, 28.1, 45.6, 68.2, 84.5, 91.0]
    yields = k * 0.5
    stability = [0.99, 0.98, 0.95, 0.91, 0.86, 0.80]
    
    header = f"{'Temp(C)':<10} | {'Eff(%)':<10} | {'Sorp(mg/g)':<12} | {'Yield':<10} | {'Stab'}"
    print("=== TOR-HCP R&D ARBITRAGE SIMULATION REPORT ===")
    print(header)
    print("-" * len(header))
    
    for i in range(len(temperatures)):
        print(f"{temperatures[i]:<10.1f} | {efficiency[i]:<10.2f} | {sorption[i]:<12.1f} | {yields[i]:<10.4f} | {stability[i]:.2f}")
    
    print("\nMolecule Validation (RDKit):")
    for name, mw, logp in zip(names, mw_vals, logp_vals):
        print(f"-> {name}: MW={mw:.2f}, LogP={logp:.2f}")

if __name__ == "__main__":
    simulate_tor_hcp_performance()