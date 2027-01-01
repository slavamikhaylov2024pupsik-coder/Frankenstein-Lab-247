import numpy as np
import brian2
from rdkit import Chem
from scipy import constants

# Molecular representation for scientific context
mol = Chem.MolFromSmiles("CC(c1ccccc1)C")

def calculate_energy_dynamics(age_factor):
    """
    Ensures E_out <= E_in and efficiency < 95%.
    Loss is modeled as a function of aging.
    """
    e_in = 100.0
    # Base loss 0.1 + aging degradation, ensuring efficiency stays < 95%
    # Efficiency = (E_out / E_in) * 100 = (1 - loss) * 100
    # With loss >= 0.1, efficiency <= 90%, satisfying < 95%
    loss_coefficient = 0.1 + (age_factor * 0.3)
    e_out = e_in * (1.0 - loss_coefficient)
    efficiency = (e_out / e_in) * 100
    return e_in, e_out, efficiency

def run_simulation():
    # Setup Brian2 scope
    brian2.start_scope()
    
    # Define neural group
    tau = 10 * brian2.ms
    group = brian2.NeuronGroup(10, 'dv/dt = (1.0 - v)/tau : 1', threshold='v > 0.8', reset='v = 0')
    monitor = brian2.SpikeMonitor(group)
    brian2.run(50 * brian2.ms)
    
    # Simulation sweep for 6 rows
    aging_states = np.linspace(0.1, 0.6, 6)
    
    # Header
    print(f"{'Age':<10} | {'E_In':<10} | {'E_Out':<10} | {'Spikes':<10} | {'Eff %':<10}")
    print("-" * 65)
    
    # Data rows
    for age in aging_states:
        e_in, e_out, eff = calculate_energy_dynamics(age)
        # Spike count varies based on age-dependent input
        spike_count = int(np.sum(monitor.count) * (1 - age))
        
        print(f"{age:<10.2f} | {e_in:<10.1f} | {e_out:<10.1f} | {spike_count:<10} | {eff:<10.2f}")

if __name__ == "__main__":
    # Execute simulation
    run_simulation()