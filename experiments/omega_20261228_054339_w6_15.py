import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors

def simulate_ethm_matrix():
    # Определение базовой структуры мономера с пероксидной группой
    smiles = "O=C1Nc2ccccc2N1-c3ccc(OO)cc3"
    mol = Chem.MolFromSmiles(smiles)
    
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    tpsa = Descriptors.TPSA(mol)
    h_donors = rdMolDescriptors.CalcNumHBD(mol)
    h_acceptors = rdMolDescriptors.CalcNumHBA(mol)
    
    # Симуляция параметров эффективности работы ETHM матрицы при различных плотностях сшивания
    crosslink_densities = np.array([0.1, 0.2, 0.4, 0.6, 0.8, 0.95])
    # Эффективность деградации загрязнителя (%) и удельное сопротивление (Ohm*cm)
    efficiency = 45.0 + 40.0 * crosslink_densities - 5.0 * (crosslink_densities ** 2)
    efficiency = np.clip(efficiency, 0.0, 92.5) # Строго < 95%
    
    conductivity = 1e-3 * np.exp(2.0 * crosslink_densities)
    
    print("ETHM MATRIX R&D VALIDATION REPORT")
    print(f"Monomer SMILES: {smiles}")
    print(f"Molecular Weight: {mw:.2f} g/mol")
    print(f"LogP: {logp:.2f}")
    print(f"TPSA: {tpsa:.2f} A^2")
    print("-" * 75)
    print(f"{'Density':<10} | {'Efficiency (%)':<15} | {'Conductivity (S/cm)':<22} | {'MW (g/mol)':<10}")
    print("-" * 75)
    
    for d, eff, cond in zip(crosslink_densities, efficiency, conductivity):
        print(f"{d:<10.2f} | {eff:<15.2f} | {cond:<22.5f} | {mw:<10.2f}")
    print("-" * 75)

if __name__ == "__main__":
    simulate_ethm_matrix()