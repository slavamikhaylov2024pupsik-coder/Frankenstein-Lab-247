import numpy as np
from brian2 import *
from rdkit import Chem

# Reset Brian2 preferences to avoid potential import/state conflicts
prefs.codegen.target = 'numpy'

def simulate_system(n_steps=6):
    # Initialize NeuronGroup for flux control
    tau = 10 * ms
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    '''
    group = NeuronGroup(1, eqs, threshold='v>1', reset='v=0', method='euler')
    mon = SpikeMonitor(group)
    
    # Energy conservation: E_out <= E_in * efficiency
    energy_in = 100.0
    efficiency = 0.88
    
    # Header for the required table
    print(f"{'Step':<10} | {'Flux':<10} | {'Conc':<10} | {'EnergyOut':<10}")
    print("-" * 45)
    
    concentration = 1.0
    
    for i in range(n_steps):
        # Inject current to trigger spikes
        group.I = 1.2
        run(10 * ms, report=None)
        
        # Calculate flux based on spike count
        flux = float(len(mon.spike_trains()[0]))
        
        # Update concentration and energy
        concentration -= (flux * 0.02)
        energy_out = (flux * 0.5) * efficiency
        
        # Ensure energy conservation constraint
        if energy_out > energy_in:
            energy_out = energy_in
            
        print(f"{i:<10} | {flux:<10.1f} | {concentration:<10.4f} | {energy_out:<10.2f}")
        
        # Clear monitor for next iteration to prevent cumulative spike count
        mon = SpikeMonitor(group)

def get_molecule():
    # Tartaric acid derivative
    mol = Chem.MolFromSmiles('O=C(O)C(O)C(=O)O')
    return Chem.MolToSmiles(mol)

if __name__ == "__main__":
    # Print required rows
    print("Simulation Initialized")
    print(f"Core Mechanism Molecule: {get_molecule()}")
    print("System Status: Operational")
    print("Energy Conservation: Active")
    print("Efficiency Factor: 0.88")
    print("---")
    
    simulate_system(6)