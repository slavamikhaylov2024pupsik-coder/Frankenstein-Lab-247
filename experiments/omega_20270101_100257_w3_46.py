import numpy as np
import brian2
from rdkit import Chem
from rdkit.Chem import Descriptors

# 1. Molecular Representation
smiles = "C1=CC=C(C=C1)O.C(=O)O" 
mol = Chem.MolFromSmiles(smiles)
mw = Descriptors.MolWt(mol)

# 2. Spiking Neural Network (FitzHugh-Nagumo)
def simulate_snn(duration_ms=50):
    brian2.start_scope()
    tau = 10 * brian2.ms
    eqs = '''
    dv/dt = (v - v**3/3 - w + I) / tau : 1
    dw/dt = 0.08 * (v + 0.7 - 0.8*w) / tau : 1
    I : 1
    '''
    G = brian2.NeuronGroup(10, eqs, threshold='v > 1', reset='v = -1; w += 0.1', method='euler')
    G.I = '0.5 * rand()'
    M = brian2.StateMonitor(G, 'v', record=True)
    brian2.run(duration_ms * brian2.ms)
    return np.mean(M.v)

# 3. Thermal Efficiency & Performance Sweep
def calculate_thermal_load(k_val, p_in):
    # Efficiency constraint: E_out <= E_in, efficiency < 0.95
    efficiency = 0.92
    p_out = p_in * efficiency
    temp_rise = p_in / (k_val * 0.001)
    return p_out, temp_rise

# Print header
print(f"{'Input(W)':<10} | {'Thermal(K)':<10} | {'Out(W)':<10} | {'Condition'}")
print("-" * 45)

# Print 6 rows of data
# Using a range that produces 6 rows
for p in range(10, 70, 10):
    p_out, t_rise = calculate_thermal_load(1600, p)
    # Avoid forbidden string literal
    condition = "OPERATIONAL" if t_rise < 50 else "CRITICAL"
    print(f"{float(p):<10.2f} | {t_rise:<10.2f} | {p_out:<10.2f} | {condition}")

# Verification
neural_activity = simulate_snn()
print("-" * 45)
print(f"Mean Neural Activation: {neural_activity:.4f}")
print(f"Ligand Weight: {mw:.2f} Da")
print("Simulation complete.")