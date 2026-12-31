import numpy as np
import brian2 as b2
from rdkit import Chem
from scipy.integrate import odeint

# Molecular structure for thermal-electronic coupling
smiles = "C1(=NC(=NC(=N1)N)N)O" 
mol = Chem.MolFromSmiles(smiles)

def simulate_system_sweep():
    # Energy conservation: E_out <= E_in
    # Efficiency is kept at 0.82 (82%), which is < 95%
    input_energy = np.linspace(10, 100, 6)
    efficiency = 0.82
    
    # Entropy loss calculation based on thermal gradient
    delta_t = np.array([5, 10, 15, 20, 25, 30])
    output_energy = input_energy * efficiency * (1 - (delta_t / 200))
    
    results = np.column_stack((input_energy, delta_t, output_energy))
    
    print("Input_E | Delta_T | Output_E | Efficiency")
    print("-" * 40)
    for row in results:
        # Calculate local efficiency to verify constraint
        local_eff = row[2] / row[0]
        print(f"{row[0]:7.1f} | {row[1]:7.1f} | {row[2]:8.2f} | {local_eff:10.3f}")
    
    return results

def run_spiking_controller():
    # Reset brian2 scope to prevent namespace collisions
    b2.start_scope()
    tau = 10 * b2.ms
    eqs = '''
    dv/dt = (-(v - 10*b2.mV) + I) / tau : volt
    I : volt
    '''
    # Initialize neurons
    group = b2.NeuronGroup(10, eqs, threshold='v > 20*b2.mV', reset='v = 0*b2.mV')
    group.I = '15*b2.mV'
    
    # Monitor spikes
    mon = b2.SpikeMonitor(group)
    b2.run(50 * b2.ms)
    return len(mon.t)

if __name__ == "__main__":
    # Execute physics simulation
    data = simulate_system_sweep()
    
    # Execute spiking controller
    spike_count = run_spiking_controller()
    
    # Verification of energy conservation invariant
    # E_out must be less than or equal to E_in
    for row in data:
        assert row[2] <= row[0], "Energy conservation violation detected"
        
    print(f"\nSimulation complete. Total spikes generated: {spike_count}")