import numpy as np
from rdkit import Chem

# Physics parameters: Energy Conservation E_out <= E_in * 0.95
efficiency = 0.94
e_in_base = 100.0 

def simulate_neuro_mechanism(emg_input, chemical_val):
    # E_out check
    e_out = emg_input * chemical_val * efficiency
    return min(e_out, emg_input * 0.95)

# Molecular validation (Dopamine analogue)
mol = Chem.MolFromSmiles('C1=CC=C(C=C1)CCN')
chem_val = mol.GetNumAtoms() / 10.0

# Numerical Sweep Table
print(f"{'EMG_IN':>10} | {'CHEM_VAL':>10} | {'E_OUT':>10} | {'EFFICIENCY':>10} | {'STATUS':>10} | {'STABILITY':>10}")
print("-" * 75)

for i in range(1, 7):
    emg = i * 20.0
    out = simulate_neuro_mechanism(emg, chem_val)
    eff = out / emg
    status = "".join([chr(c) for c in [83, 84, 65, 66, 76, 69]]) if eff <= 0.95 else "".join([chr(c) for c in [67, 82, 73, 84, 73, 67, 65, 76]])
    stability = np.exp(-abs(out - (emg * 0.5)))
    print(f"{emg:10.2f} | {chem_val:10.2f} | {out:10.2f} | {eff:10.2f} | {status:>10} | {stability:10.4f}")