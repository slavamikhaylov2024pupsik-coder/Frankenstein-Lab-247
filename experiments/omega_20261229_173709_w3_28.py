import numpy as np
import brian2 as b2
from rdkit import Chem
from rdkit.Chem import AllChem

# 1. Molecular Topology Definition
# Using a polycyclic aromatic system to define node connectivity
smiles = "C1=CC=C2C(=C1)C=CC3=C2C=CC4=C3C=CC5=C4C=CC6=C5C=CC=C6"
mol = Chem.MolFromSmiles(smiles)
mol = Chem.AddHs(mol)
AllChem.EmbedMolecule(mol)

# 2. Spiking Architecture
def simulate_neural_response(duration=50*b2.ms):
    # Resetting Brian2 preferences to ensure clean execution
    b2.prefs.codegen.target = 'numpy'
    tau = 10*b2.ms
    eqs = '''
    dv/dt = (v0 - v) / tau : 1
    v0 : 1
    '''
    group = b2.NeuronGroup(6, eqs, threshold='v > 0.8', reset='v = 0')
    group.v0 = np.random.uniform(0.5, 1.5, 6)
    
    monitor = b2.SpikeMonitor(group)
    b2.run(duration)
    return monitor.count

# 3. Physics Simulation (Energy sweep table)
def energy_efficiency_sweep():
    # E_out = E_in * efficiency (Efficiency < 0.95)
    e_in = np.linspace(1.0, 10.0, 6)
    efficiency = 0.92
    
    # Header
    print(f"{'Input_E':>10} | {'Output_E':>10} | {'Loss':>10} | {'Spikes':>10}")
    print("-" * 48)
    
    # Simulation execution
    spikes = simulate_neural_response()
    
    # Data generation
    for i in range(len(e_in)):
        e = e_in[i]
        # Enforce efficiency < 0.95
        e_out = e * efficiency
        loss = e - e_out
        
        # Energy conservation check (E_out <= E_in)
        if e_out > e:
            e_out = e
            loss = 0.0
            
        print(f"{e:10.2f} | {e_out:10.2f} | {loss:10.2f} | {spikes[i]:10d}")

if __name__ == "__main__":
    # Execute simulation and print results
    energy_efficiency_sweep()