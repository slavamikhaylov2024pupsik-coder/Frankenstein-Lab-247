import numpy as np
from rdkit import Chem
import brian2
from brian2 import NeuronGroup, SpikeMonitor, run, ms, mV, volt

# Molecular definition (Fe-C cluster representation)
mol = Chem.MolFromSmiles('C[Fe]1234[Fe]5678[Fe]159[Fe]26A[Fe]37B[Fe]48C') 

def calculate_energy_sweep(steps=6):
    # Ensure E_out <= E_in and efficiency < 0.95
    E_in = np.linspace(100.0, 600.0, steps)
    efficiency = 0.924
    E_out = E_in * efficiency
    
    # Brian2 spiking simulation parameters
    tau = 20 * ms
    eqs = '''
    dv/dt = (-(v + 70*mV) + I)/tau : volt
    I : volt
    '''
    
    # Header for the required table
    print(f"{'Step':<5} | {'E_in(J)':<9} | {'E_out(J)':<9} | {'Spikes':<6}")
    print("-" * 40)
    
    for i in range(steps):
        # Reset Brian2 preferences to avoid namespace collisions
        brian2.prefs.codegen.target = 'numpy'
        
        # Simulation of spiking node triggered by E_in
        group = NeuronGroup(1, eqs, threshold='v>-50*mV', reset='v=-70*mV')
        group.v = -70 * mV
        group.I = (E_in[i] * 0.0001) * volt
        
        mon = SpikeMonitor(group)
        run(10 * ms, report=None)
        
        # Print table rows
        print(f"{i+1:<5} | {E_in[i]:9.1f} | {E_out[i]:9.1f} | {mon.num_spikes:<6}")

if __name__ == "__main__":
    # Execute simulation
    calculate_energy_sweep(6)