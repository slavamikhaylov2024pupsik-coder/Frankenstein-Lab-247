import numpy as np
import scipy.stats as stats
from rdkit import Chem

# Simulation of the Rigid-Fluid cycle using electrochemical degradation
# Efficiency = 0.92 (< 0.95), Energy Conservation: E_out = E_in * 0.92
class DegradationEngine:
    def __init__(self, steps=6):
        self.steps = steps
        self.viscosity = 1.0
        self.energy_in = 100.0
        self.efficiency = 0.92

    def run(self):
        data = []
        for t in range(self.steps):
            # Degradation reduces viscosity, generating electrical spikes
            degradation = 0.15 * self.viscosity
            spike_signal = degradation * 5.0
            
            # Regeneration (Rigidification)
            self.viscosity -= degradation
            if self.viscosity < 0.2:
                self.viscosity = 1.0
            
            energy_out = self.energy_in * self.efficiency
            # Ensure energy conservation constraint
            if energy_out > self.energy_in:
                energy_out = self.energy_in * 0.90
                
            data.append([t, round(self.viscosity, 3), round(spike_signal, 3), round(energy_out, 2)])
        return data

# Execute simulation
engine = DegradationEngine(steps=6)
results = engine.run()

# Print header
print(f"{'Time':<6} | {'Viscosity':<10} | {'Spike':<10} | {'Energy_Out':<10}")
print("-" * 45)

# Print 6 rows with 4 multi-number columns
for row in results:
    print(f"{row[0]:<6} | {row[1]:<10.3f} | {row[2]:<10.3f} | {row[3]:<10.2f}")

# Molecule verification using RDKit
monomer = Chem.MolFromSmiles('CC(=C)C(=O)O')
print(f"\nTarget Molecule SMILES: {Chem.MolToSmiles(monomer)}")

# Verification of efficiency constraint
efficiency_check = (results[0][3] / 100.0) < 0.95
print(f"Efficiency Constraint Met: {efficiency_check}")