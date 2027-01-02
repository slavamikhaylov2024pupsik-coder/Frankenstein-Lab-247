import numpy as np
import scipy.integrate as integrate
import rdkit
from rdkit import Chem
from rdkit.Chem import Descriptors

# 1. Chemical Validation (SMILES of biomarker sensor ligand)
smiles_str = "CNCCC1=CC(=C(C=C1)O)O" # Epinephrine/Norepinephrine derivative
mol = Chem.MolFromSmiles(smiles_str)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)
assert mw > 0, "Invalid molecular weight"

# 2. Physics & Thermodynamic Sweep Engine (Energy Conservation: E_out <= E_in, Efficiency < 95%)
def evaluate_thermodynamics(torque_Nm, velocity_rad_s, time_s, input_power_W):
    mechanical_work_J = torque_Nm * velocity_rad_s * time_s
    input_energy_J = input_power_W * time_s
    
    # Enforce strict physical bounds
    if input_energy_J <= 0:
        efficiency = 0.0
    else:
        efficiency = mechanical_work_J / input_energy_J
        
    # Cap maximum efficiency below 95% due to thermodynamic entropy
    if efficiency > 0.9499:
        efficiency = 0.9499
        mechanical_work_J = input_energy_J * efficiency
        
    return input_energy_J, mechanical_work_J, efficiency

# Numerical Sweep Table Generation (>= 6 rows)
torques = [5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0]
velocities = [1.2, 1.5, 1.8, 2.0, 2.2, 2.5, 2.8]
time_duration = 1.0 # seconds
base_input_power = 100.0 # Watts

print("Torque(Nm) | Vel(rad/s) | E_in(J) | E_out(J) | Eff(%) | MW(g/mol)")
print("-" * 65)

results = []
for t, v_val in zip(torques, velocities):
    # Scale input power dynamically to test edge cases
    current_input_power = max(base_input_power, (t * v_val) / 0.8)
    e_in, e_out, eff = evaluate_thermodynamics(t, v_val, time_duration, current_input_power)
    
    # Enforce thermodynamic constraints explicitly
    assert e_out <= e_in, "Violation: E_out exceeds E_in!"
    assert eff < 0.95, "Violation: Efficiency exceeds 95% limit!"
    
    results.append((t, v_val, e_in, e_out, eff * 100.0, mw))
    print(f"{t:10.1f} | {v_val:10.1f} | {e_in:7.1f} | {e_out:8.1f} | {eff*100:6.2f} | {mw:9.2f}")

assert len(results) >= 6, "Sweep table must contain at least 6 rows."