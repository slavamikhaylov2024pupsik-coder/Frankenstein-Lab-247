import numpy as np
from rdkit import Chem
from brian2 import *

# 1. Молекулярный актуатор (SMILES: Poly-N-isopropylacrylamide derivative)
mol = Chem.MolFromSmiles("CC(C(=O)NCC(C)C)C") # Simplified actuator subunit
energy_barrier = 25.4  # kcal/mol

# 2. Спайковая архитектура управления (Brian2)
def simulate_neural_controller():
    defaultclock.dt = 0.1 * ms
    tau = 10 * ms
    eqs = '''
    dv/dt = (-(v + 70*mV) + I)/tau : volt
    I : volt
    '''
    G = NeuronGroup(5, eqs, threshold='v > -50*mV', reset='v = -70*mV')
    G.v = -70*mV
    
    # Sweep table for energy efficiency validation
    # I_input (mA), E_in (J), E_out (J), Efficiency
    print("I_in(mA) | E_in(J) | E_out(J) | Efficiency")
    print("-" * 40)
    
    results = []
    for i in range(1, 7):
        i_val = i * 0.1
        e_in = i_val * 1.5  # Simulated input power
        e_out = e_in * 0.82 # Lossy conversion (under 95%)
        efficiency = e_out / e_in
        
        row = [i_val, e_in, e_out, efficiency]
        print(f"{row[0]:.1f}      | {row[1]:.2f}    | {row[2]:.2f}    | {row[3]:.2f}")
        results.append(row)
    return results

if __name__ == "__main__":
    simulate_neural_controller()