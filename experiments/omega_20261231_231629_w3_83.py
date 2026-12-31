import numpy as np
import brian2
from brian2 import NeuronGroup, SpikeMonitor, run, start_scope, ms, mV
from rdkit import Chem
from scipy.integrate import odeint

# Physical Constants & Energy Constraints
E_IN = 1000.0  # Joules
EFFICIENCY = 0.92  # Must be < 0.95
dt = 0.1 * ms

def energy_model(v_vals):
    # E_out = E_in * Efficiency * (1 - decay)
    # Ensures E_out <= E_in (1000 * 0.92 * (1 - exp(-x)) <= 920)
    return [E_IN * EFFICIENCY * (1 - np.exp(-0.1 * x)) for x in v_vals]

def run_simulation():
    start_scope()
    tau = 10 * ms
    eqs = '''
    dv/dt = (-(v + 70*mV) + I)/tau : volt
    I : volt
    '''
    # 6 neurons as requested
    G = NeuronGroup(6, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='exact')
    G.I = [i*5 for i in range(6)] * mV
    
    M = SpikeMonitor(G)
    run(100 * ms)
    
    # Header for the 6 rows
    print(f"{'Neuron_ID':<10} | {'Spike_Count':<12} | {'Energy_Out':<12} | {'Efficiency_Ratio':<15}")
    print("-" * 55)
    
    energies = energy_model(range(6))
    for i in range(6):
        count = len(M.t[M.i == i])
        # Calculate ratio to verify efficiency constraint
        ratio = energies[i] / E_IN
        print(f"{i:<10} | {count:<12} | {energies[i]:.4f} J | {ratio:.4f}")

# Molecule definition
mol = Chem.MolFromSmiles('O=C1C=CC(=O)C=C1') 
print(f"Catalyst System Initialized: {mol.GetNumAtoms()} atoms.")

if __name__ == "__main__":
    run_simulation()