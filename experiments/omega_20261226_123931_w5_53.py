import numpy as np
from scipy.integrate import odeint
from rdkit import Chem

def simulate_actuator(current_ma, b_field_tesla):
    L = 0.05 
    force = (current_ma / 1000) * L * b_field_tesla
    efficiency = 0.82 
    return force * efficiency

currents = np.linspace(50, 500, 10)
forces = [simulate_actuator(c, 0.5) for c in currents]
effs = [0.82 for _ in currents]

print(f"{'Index':<6} | {'Current_mA':<10} | {'Force_N':<8} | {'Efficiency'}")
print("-" * 45)
for i in range(10):
    print(f"{i:<6} | {currents[i]:<10.1f} | {forces[i]:<8.4f} | {effs[i]:.2f}")

mol = Chem.MolFromSmiles('C[Si](C)(C)O[Si](C)(C)O[Si](C)(C)C')
print(f"\nMolecular Integrity Check: {mol.GetNumAtoms()} atoms in PDMS chain.")