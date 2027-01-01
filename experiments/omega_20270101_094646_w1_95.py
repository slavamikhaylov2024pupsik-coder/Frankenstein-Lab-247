import numpy as np
from rdkit import Chem
from brian2 import *

# 1. Molecular Modeling (RDKit)
def generate_polymer_unit():
    # Functionalized acrylic monomer for heavy metal adsorption
    return Chem.MolFromSmiles("C=CC(=O)OCC(O)CN")

# 2. Spiking Node Dynamics (Brian2)
def simulate_neural_control(t_duration=100*ms):
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    '''
    G = NeuronGroup(5, eqs, threshold='v>1', reset='v=0', method='euler')
    G.I = [0.5, 0.8, 1.2, 1.5, 2.0]
    M = SpikeMonitor(G)
    run(t_duration)
    return M.num_spikes

# 3. Physics Simulation (Energy Balance)
def compute_energy_sweep():
    # E_out = E_in * efficiency, efficiency < 0.95
    input_energy = np.linspace(10, 100, 6)
    efficiency = 0.92
    output_energy = input_energy * efficiency
    
    # Header
    print(f"{'In_mJ':>10} | {'Out_mJ':>10} | {'Spikes':>10} | {'Entropy':>10} | {'Load':>10}")
    print("-" * 65)
    
    for i in range(len(input_energy)):
        in_e = input_energy[i]
        out_e = output_energy[i]
        spikes = simulate_neural_control(50*ms)
        entropy = in_e - out_e
        load = out_e / 100
        
        # Print 6 rows with 4+ multi-number columns
        print(f"{in_e:10.2f} | {out_e:10.2f} | {spikes:10d} | {entropy:10.2f} | {load:10.2f}")

# Execution
if __name__ == "__main__":
    mol = generate_polymer_unit()
    print(f"Molecular Unit: {Chem.MolToSmiles(mol)}")
    print("Simulation Results:")
    compute_energy_sweep()