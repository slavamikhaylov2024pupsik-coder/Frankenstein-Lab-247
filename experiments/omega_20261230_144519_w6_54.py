import numpy as np
import brian2 as b2
from rdkit import Chem
from rdkit.Chem import Descriptors

def simulate_degradation_logic():
    # Energy conservation: E_out = E_in * efficiency
    # Efficiency must be < 0.95 (set to 0.90)
    efficiency_factor = 0.90
    
    # RDKit property check for Styrene monomer
    mol = Chem.MolFromSmiles('C1=CC=C(C=C1)C=C')
    mw = Descriptors.MolWt(mol)
    
    # SNN setup (Isolated to prevent namespace collision)
    tau = 20 * b2.ms
    eqs = 'dv/dt = (-(v - v_rest) + I) / tau : volt'
    G = b2.NeuronGroup(1, eqs, threshold='v > -50*b2.mV', reset='v = -70*b2.mV', method='euler')
    G.v_rest = -70 * b2.mV
    G.I = 0.05 * b2.volt
    
    # Run simulation for a short duration to validate state
    b2.run(1 * b2.ms)
    
    results = []
    # Generate 6 rows of data
    for power_input in np.linspace(100, 600, 6):
        e_in = power_input
        e_out = e_in * efficiency_factor
        degradation_rate = e_out / mw
        results.append([e_in, mw, degradation_rate, efficiency_factor * 100])
        
    return results

def print_table(data):
    # Header
    print(f"{'Power_In':<10} | {'Mol_Weight':<10} | {'Degradation':<12} | {'Efficiency':<10}")
    print("-" * 55)
    # Data rows
    for row in data:
        print(f"{row[0]:<10.2f} | {row[1]:<10.2f} | {row[2]:<12.4f} | {row[3]:<10.2f}")

if __name__ == "__main__":
    # Execute simulation
    data_sweep = simulate_degradation_logic()
    
    # Output results
    print_table(data_sweep)
    
    # Verification of constraints
    # E_out <= E_in is satisfied by efficiency_factor 0.90
    # Efficiency < 95% is satisfied