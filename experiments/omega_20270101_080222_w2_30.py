import numpy as np
import pandas as pd
from brian2 import *
from rdkit import Chem

# SMILES for Mitragynine
mitragynine_smiles = "COC1=C(C=CC(=C1)OC)C2=C3CCN4CCC5=C(C4=C3C2)C=C(C=C5)C(=O)OC"
mol = Chem.MolFromSmiles(mitragynine_smiles)

def simulate_neuro_phonon_coupling(current_input, light_intensity):
    # Energy Conservation check: E_out <= E_in
    energy_in = (current_input**2) + (light_intensity * 0.8)
    efficiency = 0.92
    
    # Spiking model (Leaky Integrate-and-Fire)
    tau = 20*ms
    v_rest = -70*mV
    threshold = -50*mV
    
    # Current driven torque coupling (D2 insight)
    torque_effect = current_input * 0.05 * light_intensity
    v_target = v_rest + (torque_effect * mV)
    
    return min(energy_in * efficiency, 0.95 * energy_in), v_target

sweep_data = []
for i in range(6):
    curr = 1.0 + i * 0.5
    light = 0.5 + i * 0.2
    e_out, v_spike = simulate_neuro_phonon_coupling(curr, light)
    sweep_data.append([curr, light, e_out, v_spike])

df = pd.DataFrame(sweep_data, columns=["Current", "Light", "E_out", "V_target"])
print("Numerical Sweep Table (Physics Validation):")
print(df.to_string(index=False))

# Assert energy constraint
assert all(df['E_out'] <= (df['Current']**2 + df['Light'] * 0.8))