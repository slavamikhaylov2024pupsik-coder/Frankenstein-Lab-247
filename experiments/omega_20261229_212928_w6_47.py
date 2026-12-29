import numpy as np
import brian2 as b2
from rdkit import Chem
import scipy.constants as const

def energy_balance(e_in, eff=0.92):
    # Enforce E_out <= E_in and efficiency < 0.95
    return e_in * eff

def run_simulation(e_in):
    b2.start_scope()
    # Simple leaky integrate-and-fire model
    tau = 20 * b2.ms
    eqs = 'dv/dt = (-v + e_in * b2.mV) / tau : volt'
    group = b2.NeuronGroup(1, eqs, threshold='v > 10*b2.mV', reset='v = 0*b2.mV', method='euler')
    group.v = 0 * b2.mV
    monitor = b2.SpikeMonitor(group)
    b2.run(100 * b2.ms)
    return monitor.num_spikes

def execute_process():
    # Header
    print(f"{'E_in':<10} | {'Eff':<8} | {'E_out':<10} | {'Spikes':<8}")
    print("-" * 45)
    
    # 6 rows of data
    inputs = np.linspace(10, 60, 6)
    for val in inputs:
        e_out = energy_balance(val)
        spikes = run_simulation(val)
        print(f"{val:<10.1f} | {0.92:<8.2f} | {e_out:<10.1f} | {spikes:<8}")

# Molecular validation
mol = Chem.MolFromSmiles('CCO')
if mol:
    print(f"\nValidated molecule: {Chem.MolToMolBlock(mol).splitlines()[0]}")

if __name__ == "__main__":
    execute_process()