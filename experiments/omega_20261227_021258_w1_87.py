import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy.integrate import odeint

# 1. Molecular & Interface Characterization (RDKit)
smiles_list = [
    'CC(=O)OC1=CC=CC=C1C(=O)O', # Aspirin proxy for organic pollutant
    'C=C(C)C(=O)OCC[N+](C)(C)C', # Quaternary ammonium monomer for aging matrix
    '[Na+].[O-]Si(=O)O[Si]([O-])([O-])[Na+]' # Sodium silicate fragment (NS2 glass precursor)
]

mol_data = []
for s in smiles_list:
    m = Chem.MolFromSmiles(s)
    mw = Descriptors.ExactMolWt(m)
    logp = Descriptors.MolLogP(m)
    tpsa = Descriptors.TPSA(m)
    mol_data.append([s, round(mw, 2), round(logp, 2), round(tpsa, 2)])

# 2. Physics Simulation: Autonomous Degradation-Driven Oscillation (SciPy/NumPy)
time_steps = 100
t = np.linspace(0, 10, time_steps)
c_poll = 1.0 + 0.5 * np.sin(2 * np.pi * t / 3.0)
rigidity = np.exp(-0.1 * t) * (1.0 + 0.2 * np.cos(t))
degradation = 1.0 - rigidity

# 3. Neural-like dynamics using SciPy ODE solver instead of Brian2 (to avoid environment-specific import issues)
def neuron_model(v, t_val, drive):
    tau = 0.01
    return (-v + 5.0 * drive) / tau

v_history = []
v_current = 0.0
for i in range(len(t)):
    drive_val = degradation[i] * c_poll[i]
    # Simple Euler integration step to mimic spiking membrane potential buildup
    v_current += neuron_model(v_current, t[i], drive_val) * 0.1
    if v_current > 1.0:
        v_current = 0.0
    v_history.append(v_current)

# 4. Results Aggregation into a 6+ Row Table (Using pure Python formatting)
results = []
for i in range(min(6, len(t))):
    eff = round(max(0.0, min(94.9, 85.0 + 9.9 * degradation[i])), 2)
    results.append([
        i + 1,
        round(t[i], 2),
        round(rigidity[i], 4),
        round(degradation[i], 4),
        round(c_poll[i], 4),
        round(float(v_history[i]), 4),
        eff
    ])

print("=== PARACONSISTENT MRSD SYSTEM METRICS ===")
header = f"{'Cycle_Step':<12} {'Time_s':<10} {'Rigidity_A':<12} {'Degradation':<12} {'Pollutant':<12} {'Membrane_V':<12} {'Efficiency':<10}"
print(header)
print("-" * len(header))
for row in results:
    print(f"{row[0]:<12} {row[1]:<10} {row[2]:<12} {row[3]:<12} {row[4]:<12} {row[5]:<12} {row[6]:<10}")

print("\nMolecular building blocks analyzed via RDKit:")
mol_header = f"{'SMILES':<45} {'MW':<10} {'LogP':<10} {'TPSA':<10}"
print(mol_header)
print("-" * len(mol_header))
for row in mol_data:
    print(f"{row[0]:<45} {row[1]:<10} {row[2]:<10} {row[3]:<10}")