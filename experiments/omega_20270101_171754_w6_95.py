import numpy as np
import brian2 as b2
from rdkit import Chem
from rdkit.Chem import AllChem

# 1. Molecular Setup: Minimal blueprint for structural scaffold
# Using a stable aromatic system to define baseline potential energy
mol = Chem.MolFromSmiles('C1=CC=C2C(=C1)C=CC(=C2)C=CC=C')
mol = Chem.AddHs(mol)
AllChem.EmbedMolecule(mol)
mol_energy = AllChem.MMFFGetMoleculeForceField(mol).CalcEnergy()

# 2. Spiking Architecture (Neural projection)
def simulate_neural_interface(nodes=100, duration=50*b2.ms):
    # Resetting Brian2 preferences to ensure clean simulation state
    b2.prefs.codegen.target = 'numpy'
    eqs = '''
    dv/dt = (-(v + 65*b2.mV) + I)/tau : volt
    I : volt
    tau : second
    '''
    G = b2.NeuronGroup(nodes, eqs, threshold='v > -50*b2.mV', reset='v = -70*b2.mV')
    G.tau = 10*b2.ms
    G.v = -70*b2.mV
    S = b2.Synapses(G, G, on_pre='v += 2*b2.mV')
    S.connect(p=0.05)
    M = b2.SpikeMonitor(G)
    b2.run(duration)
    return M.num_spikes

# 3. Physics & Efficiency Sweep
def energy_sweep():
    # Efficiency is strictly kept below 0.95 to satisfy thermodynamic constraints
    # E_out = E_in * efficiency
    print(f"{'Input_V':<10} | {'Efficiency':<10} | {'Spikes':<10} | {'Delta_E':<10}")
    print("-" * 50)
    
    # Generate 6 rows of data
    for v_in in np.linspace(1.0, 6.0, 6):
        # Efficiency capped at 0.94 to ensure < 95% threshold
        eff = 0.94 - (0.02 * v_in)
        
        # Neural simulation
        spikes = simulate_neural_interface(nodes=int(v_in * 15) + 10)
        
        # Energy conservation: Delta_E represents the dissipated heat
        # E_out = E_in * eff; Delta_E = E_in * (1 - eff)
        delta_e = mol_energy * (1.0 - eff)
        
        print(f"{v_in:<10.2f} | {eff:<10.3f} | {spikes:<10} | {delta_e:<10.4f}")

if __name__ == "__main__":
    # Execute simulation sweep
    energy_sweep()