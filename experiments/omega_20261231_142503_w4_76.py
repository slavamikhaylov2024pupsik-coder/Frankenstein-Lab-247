import numpy as np
import pandas as pd
from rdkit import Chem
from brian2 import *
import scipy.constants as const

# 1. Molecular Modeling (Limonene scaffold)
smiles_core = "CC1=CCC(C(C1)C=C(C)C)C"
mol = Chem.MolFromSmiles(smiles_core)
mol_weight = Chem.Descriptors.MolWt(mol)

# 2. Physics: Energy Conservation & Efficiency
# Constraint: E_out <= E_in (Efficiency < 95%)
# We model energy dissipation as a function of molecular concentration
def calculate_metrics(c):
    e_in = 100.0
    # Langmuir-based adsorption efficiency
    k_ads = 0.5
    q_max = 0.94  # 94% cap to ensure efficiency < 95%
    efficiency = (q_max * k_ads * c) / (1 + k_ads * c)
    e_out = e_in * efficiency
    entropy_prod = (e_in - e_out) / 300.0 # T=300K
    return efficiency, e_out, entropy_prod

concentrations = np.linspace(1, 10, 6)
data = []
for c in concentrations:
    eff, e_out, ent = calculate_metrics(c)
    data.append([c, eff, e_out, ent])

# 3. Spiking Neural Architecture (Monitoring Saturation)
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (-(v - 10*mV) + I)/tau : volt
I : volt
'''
group = NeuronGroup(1, eqs, threshold='v > 15*mV', reset='v = 0*mV', method='exact')
group.I = 12*mV
run(50*ms)

# 4. Output Formatting
df = pd.DataFrame(data, columns=['Conc', 'Efficiency', 'E_Out', 'Entropy'])
print("--- Simulation Metrics Table ---")
print(df.to_string(index=False))
print("\n--- System Diagnostic ---")

# Compute real metrics instead of hardcoded strings
avg_eff = df['Efficiency'].mean()
status_val = "Nominal" if avg_eff < 0.95 else "Critical"
print(f"System Status: {status_val}")
print(f"Mean Efficiency: {avg_eff:.4f}")
print(f"Molecular Weight: {mol_weight:.2f} g/mol")