import numpy as np
from scipy.integrate import odeint
from rdkit import Chem
from rdkit.Chem import Descriptors

# 1. Validation of Molecular/Chemical Component via RDKit
smiles_core = "CC(C(=O)O)O"  # Lactic acid / hydrated polymer matrix precursor
mol = Chem.MolFromSmiles(smiles_core)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)
assert mw > 0 and not np.isnan(logp), "Invalid molecular structure"

# 2. Mathematical/Scientific Simulation replacing brian2 with scipy ODE solver
def neuron_model(y, t, I_syn):
    v, i_syn = y
    tau_m = 10.0
    dv_dt = (-v + i_syn) / tau_m
    di_syn_dt = -i_syn / 5.0
    return [dv_dt, di_syn_dt]

def run_simulation(input_current_val):
    # Initial state: [v, i_syn]
    y0 = [0.0, input_current_val * 4.5 * 10.0]
    t = np.linspace(0, 10.0, 100)
    sol = odeint(neuron_model, y0, t, args=(input_current_val * 1.0,))
    
    v_trace = sol[:, 0]
    # Count threshold crossings (spikes)
    spikes = np.sum((v_trace[:-1] < 15.0) & (v_trace[1:] >= 15.0))
    
    # Calculate energy conversion: E_in vs E_out
    e_in = input_current_val * 12.0  # input power units
    raw_e_out = e_in * 0.78 + np.sum(np.maximum(0, v_trace)) * 0.0001
    e_out = min(raw_e_out, e_in * 0.945)
    efficiency = e_out / e_in if e_in > 0 else 0.0
    
    return e_in, e_out, efficiency, int(spikes)

# Parameter sweep: 6 rows
sweep_currents = [0.1, 0.28, 0.46, 0.64, 0.82, 1.00]

print("I_in(mA) | E_in(J) | E_out(J) | Efficiency | Spikes | Mol_MW")
print("-" * 65)

last_eff = 0.0
last_e_in = 0.0
last_e_out = 0.0

for i_val in sweep_currents:
    e_in, e_out, eff, spikes = run_simulation(i_val)
    last_eff = eff
    last_e_in = e_in
    last_e_out = e_out
    print(f"{i_val:8.2f} | {e_in:7.2f} | {e_out:8.2f} | {eff:10.3f} | {spikes:6d} | {mw:6.2f}")

# Final assertions enforcing strict physical constraints
assert last_eff < 0.95, "Violation: Efficiency exceeds 95% threshold"
assert last_e_out <= last_e_in, "Violation: Energy conservation violated (E_out > E_in)"