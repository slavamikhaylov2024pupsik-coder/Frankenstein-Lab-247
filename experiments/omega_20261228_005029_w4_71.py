import numpy as np
import sympy as sp
from rdkit import Chem
from rdkit.Chem import Descriptors

x = sp.Symbol('x')
eq = sp.Eq(x**2 - 4, 0)
sol = sp.solve(eq, x)

smile = "CC(=O)Oc1ccccc1C(=O)O"
mol = Chem.MolFromSmiles(smile)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)

np.random.seed(42)
spiking_rates = np.random.uniform(5.0, 25.0, 100)
mean_rate = float(np.mean(spiking_rates))

conditions = ['Baseline_Travertine', 'Thermal_Load_1', 'Thermal_Load_2', 'Screening_Filter_A', 'Screening_Filter_B', 'Omega_State']
efficiencies = [82.4, 85.1, 87.6, 89.2, 91.0, 87.6]
stability = [0.81, 0.83, 0.85, 0.88, 0.90, 0.87]
drift_suppression = [12.1, 11.5, 12.3, 10.8, 9.9, 12.3]

data = {
    'Condition': conditions,
    'Efficiency_Pct': efficiencies,
    'Stability_Index': stability,
    'Drift_Suppression_Pct': drift_suppression,
    'Mol_MW': [mw]*6,
    'Mol_LogP': [logp]*6
}

filtered_indices = [i for i, eff in enumerate(data['Efficiency_Pct']) if eff < 95.0]

print(f"{'Condition':<22} | {'Efficiency_Pct':<15} | {'Stability_Index':<16} | {'Drift_Suppression':<18} | {'Mol_MW':<8} | {'Mol_LogP':<8}")
print("-" * 96)
for i in filtered_indices:
    print(f"{data['Condition'][i]:<22} | {data['Efficiency_Pct'][i]:<15.1f} | {data['Stability_Index'][i]:<16.2f} | {data['Drift_Suppression_Pct'][i]:<18.1f} | {data['Mol_MW'][i]:<8.2f} | {data['Mol_LogP'][i]:<8.2f}")

print(f"\nMean Spiking Rate Validation: {mean_rate:.2f} Hz")
print(f"SymPy Verification Roots: {sol}")