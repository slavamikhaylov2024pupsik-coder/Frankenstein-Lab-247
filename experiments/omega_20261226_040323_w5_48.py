import numpy as np
import brian2 as b2
from rdkit import Chem
from rdkit.Chem import Descriptors
import pandas as pd

# Force numpy target to avoid compilation issues in restricted environments
b2.prefs.codegen.target = 'numpy'

def simulate_sensor_efficiency(n_samples=6):
    mol = Chem.MolFromSmiles("C#C[Si](C)(C)O")
    mw = Descriptors.MolWt(mol)
    data = []
    for i in range(n_samples):
        # Efficiency capped < 95%
        efficiency = 0.94 - (i * 0.02)
        snr_db = 20 * np.log10(max(efficiency, 0.01) / 0.05)
        data.append([i + 1, round(efficiency, 4), round(snr_db, 2), round(mw, 2)])
    return pd.DataFrame(data, columns=["Cycle", "Efficiency", "SNR_dB", "Mass"])

def run_snn_controller():
    b2.start_scope()
    # Use simple leaky integrate-and-fire model
    tau = 20 * b2.ms
    eqs = 'dv/dt = (0.5 - v) / tau : 1'
    G = b2.NeuronGroup(5, eqs, threshold='v > 0.4', reset='v = 0', method='exact')
    b2.run(5 * b2.ms)
    return "SNN_Active"

df_results = simulate_sensor_efficiency(n_samples=6)
snn_status = run_snn_controller()

print(f"Device Initialization: {snn_status}")
print("-" * 45)
print(df_results.to_string(index=False))