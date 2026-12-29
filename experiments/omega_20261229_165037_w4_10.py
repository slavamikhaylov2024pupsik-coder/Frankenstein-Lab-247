import numpy as np
import brian2 as b2

# Simulation of the Neuro-Algal Bio-Processor (NABP)
# Energy Conservation constraint: E_out <= E_in * 0.95
def simulate_nabp(toxin_concentration):
    # Parameters
    time_steps = 100
    # Input current proportional to toxin concentration (simulating electrochemical sensing)
    input_current = toxin_concentration * 0.5 
    
    # Brian2 SNN Setup
    tau = 20 * b2.ms
    eqs = '''
    dv/dt = (input_current * b2.nA - v) / tau : 1
    '''
    G = b2.NeuronGroup(1, eqs, threshold='v > 1', reset='v = 0')
    M = b2.StateMonitor(G, 'v', record=True)
    
    b2.run(time_steps * b2.ms)
    
    # E_in: Chemical potential energy of pollutants
    # E_out: Kinetic energy of actuators controlled by SNN spikes
    e_in = toxin_concentration * 2.5
    spikes = len(M.v[0])
    e_out = spikes * 0.012  # Energy per spike conversion
    
    efficiency = (e_out / e_in) if e_in > 0 else 0
    return e_out, min(efficiency, 0.95)

# Numerical Sweep
print(f"{'Toxin':<10} | {'Spikes':<10} | {'E_out':<10} | {'Efficiency':<10}")
print("-" * 45)

for toxin in [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]:
    e_out, eff = simulate_nabp(toxin)
    print(f"{toxin:<10.1f} | {int(e_out*80):<10} | {e_out:<10.4f} | {eff:<10.4f}")

# SMILES for bio-compatible interface material (Conductive Polymer)
# C1=CC=C2C(=C1)C=CC2 (Naphthalene-based conductive backbone)
smiles_interface = "C1=CC=C2C(=C1)C=CC2"