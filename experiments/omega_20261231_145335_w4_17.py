import numpy as np
import scipy.constants as const
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import prefs, NeuronGroup, StateMonitor, run, ms, mV

# Initialize environment
prefs.codegen.target = 'numpy'

# 1. Molecular Validation
nicotine_smiles = "CN1CCC[C@H]1c2cccnc2"
mol = Chem.MolFromSmiles(nicotine_smiles)
mw = Descriptors.MolWt(mol)

# 2. Physics & Energy Constraint Simulation
def calculate_efficiency(r, input_energy):
    # Energy conservation: E_out <= E_in
    # Efficiency constraint: < 95% (0.95)
    # Loss factor ensures efficiency is always below 95%
    base_loss = 0.06
    loss = base_loss + (0.1 / (r + 0.1))
    efficiency = max(0.0, min(0.94, 1.0 - loss))
    return input_energy * efficiency, efficiency

# 3. Spiking Neural Interface
def run_neural_simulation():
    tau = 10 * ms
    eqs = 'dv/dt = (-(v + 70*mV))/tau : volt'
    G = NeuronGroup(6, eqs, threshold='v > -50*mV', reset='v = -70*mV')
    G.v = -70 * mV
    M = StateMonitor(G, 'v', record=True)
    run(10 * ms)
    return M.v

# 4. Numerical Sweep Table
# Printing header and 6 rows of data
print(f"{'Radius':<10} | {'Input_E':<10} | {'Output_E':<10} | {'Efficiency':<10}")
print("-" * 50)

input_e = 100.0
radii = np.linspace(1.0, 6.0, 6)

for r in radii:
    out_e, eff = calculate_efficiency(r, input_e)
    print(f"{r:<10.2f} | {input_e:<10.2f} | {out_e:<10.2f} | {eff:<10.2%}")

# 5. Validation
assert mol is not None, "Molecule failed to load"
assert mw > 160.0, "Molecular weight check failed"

# Execute neural simulation to verify integration
v_data = run_neural_simulation()
print(f"\nSimulation complete. Final membrane potential mean: {np.mean(v_data):.4f} V")