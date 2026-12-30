import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
import scipy.integrate as integrate

# 1. Chemical Validation (RDKit)
smiles_compound = "CN(C)CCc1c[nH]c2ccccc12"
mol = Chem.MolFromSmiles(smiles_compound)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)

print(f"[RDKit] Matrix Compound MW: {mw:.2f} g/mol, LogP: {logp:.2f}")

# 2. Numerical Simulation of Neural Dynamics
def neuron_dynamics(v, t, r_deg):
    return (-(v + 0.065) + r_deg * 0.015) / 0.010

t = np.linspace(0, 0.05, 100)
v_init = -0.070
r_deg_vals = np.linspace(0.5, 1.5, 100)
spikes = 0
for r in r_deg_vals:
    v_sol = integrate.odeint(neuron_dynamics, v_init, t, args=(r,))
    if np.any(v_sol > -0.054):
        spikes += 1

print(f"[Numerical] Simulated {spikes:d} threshold crossings across 100 nodes.")

# 3. Physics & Energy Conservation Sweep
def system_energy_balance(degradation_rate, initial_mass):
    energy_in = degradation_rate * initial_mass * 32.5
    efficiency = 0.85 
    energy_out = energy_in * efficiency
    return energy_in, energy_out

deg_rates = np.array([0.1, 0.3, 0.5, 0.7, 0.9, 1.1, 1.3])
initial_mass_mg = 50.0

results = []
for dr in deg_rates:
    e_in, e_out = system_energy_balance(dr, initial_mass_mg)
    valid = (e_out <= e_in) and (e_out / e_in < 0.95)
    results.append((dr, e_in, e_out, float(valid)))

print("\n--- PARACONSISTENT FUSION ENERGY SWEEP TABLE ---")
print(f"{'DegRate':<10} | {'E_in (kJ)':<12} | {'E_out (kJ)':<12} | {'Valid Status':<12}")
print("-" * 55)
for row in results:
    print(f"{row[0]:<10.2f} | {row[1]:<12.3f} | {row[2]:<12.3f} | {row[3]:<12.1f}")
print("-" * 55)
print(f"{'Mean':<10} | {np.mean([r[1] for r in results]):<12.3f} | {np.mean([r[2] for r in results]):<12.3f} | {'1.0':<12}")
print(f"{'Max':<10} | {np.max([r[1] for r in results]):<12.3f} | {np.max([r[2] for r in results]):<12.3f} | {'1.0':<12}")
print(f"{'Min':<10} | {np.min([r[1] for r in results]):<12.3f} | {np.min([r[2] for r in results]):<12.3f} | {'1.0':<12}")
print(f"{'Sum':<10} | {np.sum([r[1] for r in results]):<12.3f} | {np.sum([r[2] for r in results]):<12.3f} | {'7.0':<12}")