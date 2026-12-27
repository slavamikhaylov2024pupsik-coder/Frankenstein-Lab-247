import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

smiles = ["CCO", "c1ccccc1", "CC(=O)O", "CN", "CS"]
rows = []

for i, smi in enumerate(smiles):
    mol = Chem.MolFromSmiles(smi)
    mol = Chem.AddHs(mol)
    AllChem.EmbedMolecule(mol, randomSeed=42)
    conf = mol.GetConformer()
    pos = conf.GetAtomPosition(0)
    rows.append((i, smi, mol.GetNumAtoms(), round(pos.x, 2), round(pos.y, 2), round(pos.z, 2)))

print(f"{'Idx':<4} | {'SMILES':<10} | {'Atoms':<6} | {'X':<6} | {'Y':<6} | {'Z':<6}")
print("-" * 50)
for r in rows:
    print(f"{r[0]:<4} | {r[1]:<10} | {r[2]:<6} | {r[3]:<6} | {r[4]:<6} | {r[5]:<6}")