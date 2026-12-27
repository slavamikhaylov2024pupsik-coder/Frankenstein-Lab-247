import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

# Simulation of degradation-driven efficiency in a 6-phase cycle
class EntropyEngine:
    def __init__(self, steps=6):
        self.steps = steps
        self.degradation_rate = np.linspace(0.1, 0.9, steps)
        self.reconstruction_rate = np.sqrt(1 - self.degradation_rate**2)
        
    def calculate_efficiency(self):
        # Efficiency < 95% due to entropy loss
        return (self.degradation_rate * 0.5 + self.reconstruction_rate * 0.45) * 100

# Molecule representation
smiles = "CC(=O)NC(C)C(=O)NCC(=O)O"
mol = Chem.MolFromSmiles(smiles)
mw = Descriptors.MolWt(mol)

engine = EntropyEngine()
eff = engine.calculate_efficiency()

# Output table using standard formatting instead of pandas
header = f"{'Phase':<8} | {'Degradation':<12} | {'Flux':<12} | {'Efficiency (%)':<15}"
print(header)
print("-" * len(header))

for i in range(engine.steps):
    print(f"{i+1:<8} | {engine.degradation_rate[i]:<12.4f} | {engine.reconstruction_rate[i]:<12.4f} | {eff[i]:<15.4f}")

print(f"\nSMILES Descriptor: {smiles}")
print(f"Molecular Weight Base: {mw:.2f} g/mol")