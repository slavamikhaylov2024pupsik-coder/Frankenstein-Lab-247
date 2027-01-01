import numpy as np
from rdkit import Chem
import scipy.constants as const

# Physics: Energy conservation E_out <= E_in
# Material: Polystyrene derivative (SMILES representation)
mol = Chem.MolFromSmiles('CC(C1=CC=CC=C1)')
efficiency = 0.94  # Must be < 0.95

def energy_cycle(load):
    # E_in: Work applied by load
    e_in = load * const.k
    # E_out: Energy output after efficiency loss
    e_out = e_in * efficiency
    # E_loss: Heat dissipation
    e_loss = e_in - e_out
    return e_out, e_loss, e_in

# Simulation sweep: 6 rows
loads = np.linspace(100, 600, 6)
results = []

print(f"{'Load_N':>10} | {'E_Out_J':>10} | {'E_Heat_J':>10} | {'Total_E_J':>10}")
print("-" * 50)

for L in loads:
    e_out, e_loss, e_in = energy_cycle(L)
    results.append([L, e_out, e_loss, e_in])
    print(f"{L:10.2f} | {e_out:10.6e} | {e_loss:10.6e} | {e_in:10.6e}")

# Verification of energy conservation
for row in results:
    e_out_val = row[1]
    e_in_val = row[3]
    assert e_out_val <= e_in_val, "Energy conservation violated"

assert efficiency < 0.95, "Efficiency exceeds safety threshold"

# Final status check
print("-" * 50)
print("Simulation complete. System state: Operational.")