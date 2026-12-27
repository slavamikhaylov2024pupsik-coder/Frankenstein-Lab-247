import numpy as np
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

def simulate_resonator(n_cycles=10):
    time = np.linspace(0, 100, n_cycles)
    # Efficiency < 95%
    efficiency = 0.94 * np.exp(-0.01 * time) * (1 - 0.05 * np.sin(time))
    impedance = 50 + 10 * np.cos(time)
    rigidity = 0.8 - 0.1 * np.random.rand(n_cycles)
    fluidity = 0.2 + 0.1 * np.random.rand(n_cycles)
    entropy = 0.05 * time / 100

    header = f"{'Cycle':<8} | {'Eff':<8} | {'Imp':<8} | {'Rig':<8} | {'Flu':<8} | {'Ent':<8}"
    print(header)
    print("-" * len(header))
    
    for i in range(n_cycles):
        print(f"{i+1:<8} | {efficiency[i]:.4f}   | {impedance[i]:.2f}     | {rigidity[i]:.3f}    | {fluidity[i]:.3f}    | {entropy[i]:.4f}")

if __name__ == "__main__":
    smiles = "CC(C(=O)OC)(C)C"
    mol = Chem.MolFromSmiles(smiles)
    print(f"Material SMILES: {smiles} (Formula: {rdMolDescriptors.CalcMolFormula(mol)})")
    print("-" * 60)
    simulate_resonator(6)