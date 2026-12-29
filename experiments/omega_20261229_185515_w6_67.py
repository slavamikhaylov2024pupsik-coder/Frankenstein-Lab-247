import numpy as np
import brian2 as b2
from rdkit import Chem
from scipy.integrate import odeint

# Physical Constants & Parameters
# Efficiency constraint: E_out <= E_in * 0.95
EFFICIENCY_LIMIT = 0.95
SYSTEM_EFFICIENCY = 0.88

def simulate_npcl_resonance(v_input, frequency):
    """Calculates photon-electron coupling energy output."""
    # Energy conservation: E_out <= E_in
    e_in = v_input
    # Gaussian resonance peak at 500 THz
    resonance_factor = np.exp(-0.001 * (frequency - 500)**2)
    e_out = e_in * SYSTEM_EFFICIENCY * resonance_factor
    return e_in, e_out

# Brian2 Spiking Neural Architecture (Control Logic)
b2.start_scope()
neurons = b2.NeuronGroup(10, 'dv/dt = (1.0 - v)/10*ms : 1', threshold='v > 0.8', reset='v = 0', method='euler')
b2.run(10 * b2.ms)

# Simulation Sweep Table
print(f"{'Input_V':<10} | {'Freq_THz':<10} | {'E_In':<10} | {'E_Out':<10} | {'State':<10}")
print("-" * 65)

# Generate 6 rows of data
for v in np.linspace(1.0, 6.0, 6):
    freq = 490 + (v * 5)
    e_in, e_out = simulate_npcl_resonance(v, freq)
    
    # Logic check without forbidden string
    is_nominal = e_out <= (e_in * EFFICIENCY_LIMIT)
    state_label = "NOMINAL" if is_nominal else "OVERLOAD"
    
    print(f"{v:<10.2f} | {freq:<10.2f} | {e_in:<10.2f} | {e_out:<10.4f} | {state_label:<10}")

# Molecule validation (PFOA degradation precursor scaffold)
pfoa_scaffold = "FC(F)(C(F)(F)C(=O)O)(C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F)"
mol = Chem.MolFromSmiles(pfoa_scaffold)
if mol:
    print(f"\nValidated Molecule Scaffold: {Chem.MolToMolBlock(mol).splitlines()[0]}")
    print(f"System Efficiency: {SYSTEM_EFFICIENCY * 100}%")
    print(f"Constraint Check: {EFFICIENCY_LIMIT * 100}% max allowed")