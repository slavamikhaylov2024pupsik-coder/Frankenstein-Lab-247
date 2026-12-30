import numpy as np
import brian2 as b2
from rdkit import Chem

# 1. SMILES Structure for degraded polymer interface
polymer = Chem.MolFromSmiles("CCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCC")
print(f"Molecular Interface: {Chem.MolToSmiles(polymer)}")

# 2. Spiking Neural Architecture
def simulate_neural_control():
    b2.start_scope()
    tau = 10 * b2.ms
    eqs = '''dv/dt = (I - v)/tau : 1'''
    group = b2.NeuronGroup(1, eqs, threshold='v>1', reset='v=0', method='euler')
    group.I = 2.0
    M = b2.SpikeMonitor(group)
    b2.run(50 * b2.ms)
    return M.num_spikes

# 3. Energy Sweep: Efficiency vs Resonance
def sweep_performance():
    # E_out <= E_in and efficiency < 0.95
    E_in = np.array([10.0, 25.0, 50.0, 75.0, 90.0, 100.0])
    efficiency = 0.92 
    E_out = E_in * efficiency
    
    # Header
    print(f"{'E_in (mW)':<12} | {'E_out (mW)':<12} | {'Efficiency':<12} | {'Loss (mW)':<12}")
    print("-" * 55)
    
    # Data rows (6 rows, 4 columns)
    for i in range(len(E_in)):
        loss = E_in[i] - E_out[i]
        print(f"{E_in[i]:<12.2f} | {E_out[i]:<12.2f} | {efficiency:<12.2f} | {loss:<12.2f}")

if __name__ == "__main__":
    # Execute neural simulation
    spike_count = simulate_neural_control()
    print(f"Neural Pulse Count: {spike_count}")
    
    # Execute energy conservation table
    sweep_performance()