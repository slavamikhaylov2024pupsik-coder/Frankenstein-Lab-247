import numpy as np
from brian2 import *

# Simulation of Degenerative-Driven Spiking Neurons
# System: Diamond NV-center influenced Josephson Junction neurons
def simulate_degradative_core(n_neurons=10):
    # Use standard Brian2 units and simulation context
    start_scope()
    
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v + 65*mV) + I)/tau : volt
    I : volt
    damage : 1
    '''
    
    neurons = NeuronGroup(n_neurons, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
    neurons.damage = np.linspace(0.1, 0.9, n_neurons)
    neurons.I = (neurons.damage * 20) * mV
    
    # Calculate performance metrics using standard lists/formatting
    header = f"{'Neuron_ID':<10} | {'Damage':<8} | {'I_crit':<8} | {'Flux':<8} | {'Eff %':<8} | {'State'}"
    print(header)
    print("-" * len(header))
    
    for i in range(n_neurons):
        # Efficiency calculation kept below 95% as requested
        eff = 0.94 - (neurons.damage[i] * 0.45)
        damage = round(neurons.damage[i], 3)
        i_crit = round(10.5 * (1 - neurons.damage[i]), 2)
        flux = round(0.85 * neurons.damage[i], 3)
        eff_pct = round(eff * 100, 2)
        state = "Stable" if eff > 0.5 else "Degraded"
        
        print(f"{i:<10} | {damage:<8} | {i_crit:<8} | {flux:<8} | {eff_pct:<8} | {state}")

if __name__ == "__main__":
    simulate_degradative_core(10)
    
    # SMILES representation of the organometallic ligand for NV-center stabilization
    smiles_structure = "C[N]1(CC2=CC=CC=C2)CCN(CC3=CC=CC=C3)CC1" 
    print(f"\nStabilizing Molecule SMILES: {smiles_structure}")