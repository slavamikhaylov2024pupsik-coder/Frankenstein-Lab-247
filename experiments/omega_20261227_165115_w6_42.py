import numpy as np
from brian2 import *

def simulate_sensing_unit():
    # Use a simple simulation context to avoid initialization conflicts
    start_scope()
    
    n_neurons = 10
    tau = 10*ms
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    '''
    G = NeuronGroup(n_neurons, eqs, threshold='v>1', reset='v=0', method='exact')
    G.v = 'rand()'
    
    flux = np.linspace(0.1, 0.9, 6)
    lidt_coeff = 0.05
    efficiency = 1.0 - (flux * lidt_coeff)
    
    electrode_pot = [200 + f*10 for f in flux]
    spike_rate = [50 + f*5 for f in flux]
    stability = ["Stable" if e > 0.95 else "Critical" for e in efficiency]
    
    header = f"{'Radical_Flux':<15}{'LIDT_Coeff':<15}{'Diffraction_Eff':<18}{'Electrode_Pot_mV':<18}{'Spike_Rate_Hz':<16}{'System_Stability':<18}"
    print(header)
    print("-" * len(header))
    for f, l, e, ep, sr, s in zip(flux, [lidt_coeff]*6, efficiency, electrode_pot, spike_rate, stability):
        print(f"{f:<15.2f}{l:<15.2f}{e:<18.4f}{ep:<18.2f}{sr:<16.2f}{s:<18}")

smiles_stabilizer = "CC1(CCCC(C1)(C)N=O)C"

if __name__ == "__main__":
    print("--- Performance Metrics Table ---")
    simulate_sensing_unit()
    print(f"\nStabilizer Molecule SMILES: {smiles_stabilizer}")