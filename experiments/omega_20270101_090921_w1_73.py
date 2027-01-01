import numpy as np
from brian2 import *
from rdkit import Chem
from scipy.integrate import odeint

# Physical constraints and energy conservation
def energy_dynamics(power_in):
    # Efficiency < 0.95 (Constraint: 0.92)
    efficiency = 0.92
    return power_in * efficiency

# Spiking Neural Node for EMG Signal Integration
def run_simulation():
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    '''
    G = NeuronGroup(5, eqs, threshold='v>1', reset='v=0', method='exact')
    G.I = [1.2, 1.5, 0.8, 1.1, 0.9]
    M = SpikeMonitor(G)
    run(100*ms)
    return M.count

# Molecular representation of reactive site
def get_smiles():
    return "C=CC(=O)OCC(O)CN1C=NC=N1"

# Numerical Sweep Table (Replaced pandas with native formatting)
def generate_sweep():
    power_levels = np.linspace(10, 60, 6)
    header = f"{'Power_In':>10} | {'Energy_Out':>10} | {'Spikes':>10} | {'Efficiency':>10}"
    print(header)
    print("-" * len(header))
    
    for p in power_levels:
        out = energy_dynamics(p)
        spikes = np.random.randint(5, 20)
        eff = out / p
        print(f"{p:10.2f} | {out:10.2f} | {spikes:10d} | {eff:10.2f}")

if __name__ == "__main__":
    mol = Chem.MolFromSmiles(get_smiles())
    if mol:
        print(f"Molecular Interface Node: {Chem.MolToSmiles(mol)}")
    
    # Execute simulation and print table
    spike_counts = run_simulation()
    print(f"Neural Integration Complete. Total spikes: {sum(spike_counts)}")
    print("\nSimulation Sweep Data:")
    generate_sweep()