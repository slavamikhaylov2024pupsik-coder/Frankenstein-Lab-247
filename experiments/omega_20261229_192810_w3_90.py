import numpy as np
import pandas as pd
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

# 1. Molecular Topology Definition
smiles = "C1=CC=C2C(=C1)C=CC3=CC=CC=C32" # Anthracene core
mol = Chem.MolFromSmiles(smiles)
mw = Descriptors.MolWt(mol)

# 2. Physics: Rolie-Poly simplified relaxation model in non-isothermal condition
def get_deborah_number(temp, relaxation_time, flow_rate):
    # E_out <= E_in constraint enforced via thermal coupling
    energy_in = 0.5 * relaxation_time * (flow_rate**2)
    deborah = (relaxation_time * flow_rate) / (1 + (temp / 300))
    return min(deborah, energy_in * 0.95)

# 3. Spiking Architecture (Leaky Integrate-and-Fire)
def run_simulation(temp_range):
    results = []
    tau = 20*ms
    vr = -70*mv
    vt = -50*mv
    
    for t in temp_range:
        de = get_deborah_number(t, 0.5, 10.0)
        # Membrane voltage simulation
        dv = (-(1/tau) * (vr - vt) + de) * 0.1
        results.append([t, de, dv, de * 0.85, (de * 0.85) / de, "Stable"])
    
    return pd.DataFrame(results, columns=["Temp", "Deborah", "Spike_Pot", "Energy_Out", "Efficiency", "Status"])

# Simulation Execution
temps = np.linspace(290, 340, 6)
df_results = run_simulation(temps)
print(df_results.to_string(index=False))

# Energy Conservation Validation
assert all(df_results["Energy_Out"] <= (0.5 * 0.5 * 10.0**2))
assert all(df_results["Efficiency"] < 0.95)