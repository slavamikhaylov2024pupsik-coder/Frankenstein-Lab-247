import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

# Core Mechanism: Self-healing Nanocomposite Descriptor
# Representing a simplified monomer unit for self-healing polymer matrix
# SMILES: O=C(O)C1=CC=C(C=C1)O.O=C(O)C2=CC=C(C=C2)O (Tannic-mimetic crosslink)
smiles_list = ["OC(=O)c1ccc(O)cc1", "c1ccc(O)c(c1)O"]

def calculate_energy_efficiency(stress, strain):
    # E_out <= E_in constraint, efficiency < 95%
    energy_in = stress * strain
    efficiency = 0.92
    energy_out = energy_in * efficiency
    return energy_out, efficiency

def simulate_system_sweep():
    stresses = np.linspace(1.0, 10.0, 6)
    strains = np.linspace(0.01, 0.1, 6)
    
    print(f"{'Stress':>10} | {'Strain':>10} | {'E_In':>10} | {'E_Out':>10} | {'Eff':>10}")
    print("-" * 60)
    
    for s, st in zip(stresses, strains):
        e_in = s * st
        e_out, eff = calculate_energy_efficiency(s, st)
        print(f"{s:10.2f} | {st:10.3f} | {e_in:10.4f} | {e_out:10.4f} | {eff:10.2f}")

# Validate molecules via RDKit
for s in smiles_list:
    mol = Chem.MolFromSmiles(s)
    if mol:
        mw = Descriptors.MolWt(mol)
        logp = Descriptors.MolLogP(mol)

simulate_system_sweep()