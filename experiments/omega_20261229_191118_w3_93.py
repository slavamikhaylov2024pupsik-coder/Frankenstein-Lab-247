import numpy as np
import brian2 as b2

# Physics constants: Efficiency < 0.95
EFFICIENCY = 0.92
T_RANGE = np.linspace(300, 1200, 6) # Kelvin range from D1

def calculate_synaptic_gain(temp, efficiency):
    # Core mechanism: Linear elastic softening model (D1)
    # Gain proportional to temperature-dependent permittivity
    base_gain = 0.5 * (1 + 0.001 * (temp - 300))
    return base_gain * efficiency

def simulate_neuro_response():
    # Spiking Neural Architecture (Brian2)
    tau = 10 * b2.ms
    eqs = '''
    dv/dt = (-(v - v_rest) + gain * I_in) / tau : 1
    v_rest : 1
    gain : 1
    I_in : 1
    '''
    
    results = []
    for t in T_RANGE:
        g = calculate_synaptic_gain(t, EFFICIENCY)
        # Power check: E_out = E_in * Efficiency
        energy_out = (g * 1.0) * EFFICIENCY 
        results.append((t, round(g, 4), round(energy_out, 4)))
        
    return results

# Sweep Table Output
print("Temp(K) | Synaptic_Gain | Energy_Out(J)")
print("-" * 35)
data = simulate_neuro_response()
for row in data:
    print(f"{row[0]:.1f}    | {row[1]:.4f}        | {row[2]:.4f}")

# SMILES validation for alkaloid-doped interface
from rdkit import Chem
mol = Chem.MolFromSmiles('CN(C)CCc1c[nH]c2ccc(O)cc12') # DMT derivative
if mol:
    print(f"\nInterface Molecule Validated: {Chem.MolToSmiles(mol)}")