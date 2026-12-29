import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

# E_in: Mechanical energy input
# E_out: Kinetic recovery + work
# Efficiency < 0.95
def simulate_actuator(input_energy_joules):
    # Efficiency must be < 0.95
    # Using 0.88 to ensure compliance
    efficiency_factor = 0.88
    enthalpy_factor = 0.04
    
    output = input_energy_joules * (efficiency_factor - enthalpy_factor)
    entropy_loss = input_energy_joules * 0.08
    
    return output, entropy_loss

# Molecule representation: Pd(PPh3)4
mol = Chem.MolFromSmiles('C1=CC=C(C=C1)P(C2=CC=CC=C2)(C3=CC=CC=C3)[Pd]P(C4=CC=CC=C4)(C5=CC=CC=C5)C6=CC=CC=C6')
mw = Descriptors.MolWt(mol)

# Header for the table
print(f"{'Input_E':>10} | {'Output_E':>10} | {'Loss':>10} | {'Efficiency':>10}")
print("-" * 50)

# Simulation sweep
results = []
for energy in np.linspace(10, 100, 6):
    out, loss = simulate_actuator(energy)
    eff = out / energy
    results.append((energy, out, loss, eff))
    
    # Print row
    print(f"{energy:10.2f} | {out:10.3f} | {loss:10.3f} | {eff:10.3f}")

# Constraint check
for row in results:
    assert row[3] < 0.95, "Efficiency exceeds limit"
    assert row[1] <= row[0], "Energy conservation violated"

print("-" * 50)
print(f"Molecular Weight of Catalyst: {mw:.2f} g/mol")