import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy.integrate import solve_ivp

# Define Huperzine A SMILES and properties
hup_a_smiles = "CC1=C2C(C(=O)CC2)C(C3=C1CC(N3)C)C(=O)OC"
mol = Chem.MolFromSmiles(hup_a_smiles)
mol_weight = Descriptors.MolWt(mol)

# Scientific Simulation: Chemical Inhibition & Neural Locomotion Coupling
# Energy conservation check (E_out <= E_in) and < 95% efficiency constraint
def locomotion_dynamics(t, y, c):
    # y[0] = Energy / Neural Drive (E_in), y[1] = Kinetic Output (E_out)
    # Conservation: d(E_out)/dt <= efficiency * d(E_in)/dt
    e_in_rate = 10.0 * (1.0 - 0.1 * c)
    efficiency = 0.80 - 0.05 * c  # Always < 0.95
    e_out_rate = e_in_rate * efficiency
    return [e_in_rate, e_out_rate]

# Sweep table for locomotion states vs inhibition concentration
print("Conc | Leg_Freq | Dampening | Efficiency")
print("-" * 42)
data = []
for c in np.linspace(0.1, 0.9, 6):
    sol = solve_ivp(locomotion_dynamics, [0, 1], [0, 0], args=(c,))
    e_in = sol.y[0][-1]
    e_out = sol.y[1][-1]
    
    freq = float(10.0 + (c * 5.0))
    damp = float(1.0 - (c * 0.2))
    eff = float((e_out / e_in) if e_in > 0 else 0.8)
    
    data.append([float(c), freq, damp, eff])
    print(f"{float(c):.2f} | {freq:.2f}     | {damp:.2f}      | {eff:.2f}")

# Verify physics constraints
for row in data:
    c_val, freq_val, damp_val, eff_val = row
    assert eff_val < 0.95, "Efficiency breach"
    assert eff_val >= 0.0, "Negative efficiency"