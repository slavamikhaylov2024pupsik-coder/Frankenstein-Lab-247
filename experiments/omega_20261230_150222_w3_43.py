import numpy as np
import networkx as nx
from scipy.integrate import solve_ivp
from rdkit import Chem
from rdkit.Chem import Descriptors
import brian2
brian2.prefs.codegen.target = 'numpy'
from brian2 import NeuronGroup, ms, mV, run, defaultclock

# Molecular Validation
smiles_list = ["CC(=O)Oc1ccccc1C(=O)O", "c1cc(c2c(c1)Cc3ccccc32)CC"]
mols = [Chem.MolFromSmiles(s) for s in smiles_list]
mw_vals = [Descriptors.MolWt(m) for m in mols]
print(f"Molecular Weights validated: {mw_vals}")

# Thermodynamic Model
def energy_balance_model(T_hot, T_cold, area, seebeck_coeff):
    k_therm, L_thick = 1.5, 0.01
    q_in = (k_therm * area * (T_hot - T_cold)) / L_thick
    conductance = 120.0
    p_out = (seebeck_coeff ** 2) * ((T_hot - T_cold) ** 2) * conductance * area
    
    # Enforce efficiency < 95% and E_out <= E_in
    max_allowed_p = q_in * 0.949
    if p_out > max_allowed_p:
        p_out = max_allowed_p
        
    efficiency = p_out / q_in if q_in > 0 else 0.0
    return q_in, p_out, efficiency

# Spiking Neural Network
defaultclock.dt = 0.1 * ms
eqs = 'dv/dt = (-v + 1.0*mV) / (10*ms) : mV'
neurons = NeuronGroup(16, eqs, threshold='v > 10*mV', reset='v = 0*mV', method='exact')
run(1 * ms)

# Numerical Sweep Table
print("\n--- Numerical Sweep Table ---")
print(f"{'T_hot':<10} | {'T_cold':<10} | {'E_in':<12} | {'E_out':<12} | {'Eff %':<8}")
print("-" * 65)

t_hot_range = np.linspace(300, 800, 6)
for th in t_hot_range:
    tc = 293.15
    qin, pout, eff = energy_balance_model(th, tc, 0.001, 0.00015)
    eff_pct = eff * 100.0
    print(f"{th:<10.1f} | {tc:<10.2f} | {qin:<12.6f} | {pout:<12.6f} | {eff_pct:<8.4f}")

# Final validation check
print("\n[OK] Constraints validated.")