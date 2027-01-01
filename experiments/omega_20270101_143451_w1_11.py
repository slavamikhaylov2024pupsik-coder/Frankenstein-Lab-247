import numpy as np
import brian2 as b2
from rdkit import Chem

# Physics parameters
EFFICIENCY = 0.85
V_THRESHOLD = 0.02
DT = 0.1 * b2.ms

def simulate_neuro_metabolic_load(steps=6):
    """Simulates the core mechanism: Energy-gated spike training."""
    b2.start_scope()
    
    tau = 10 * b2.ms
    eqs = '''
    dv/dt = (-(v - 0.01*b2.volt) + I_ext) / tau : volt
    I_ext : volt
    '''
    neurons = b2.NeuronGroup(10, eqs, threshold='v > 0.02*b2.volt', reset='v = 0*b2.volt', method='euler')
    mon = b2.SpikeMonitor(neurons)
    
    energy_in = np.linspace(0.1, 0.6, steps)
    
    # Header for the required table
    print(f"{'E_in(W)':<10} | {'E_out(W)':<10} | {'Spikes':<10} | {'Entropy':<10}")
    print("-" * 50)
    
    for e in energy_in:
        # Energy conservation constraint: E_out <= E_in * EFFICIENCY
        # Efficiency is kept < 95% (0.85)
        e_out = e * EFFICIENCY
        entropy = e - e_out
        
        # SNN pulse
        neurons.I_ext = e_out * b2.volt
        b2.run(10 * b2.ms)
        spikes = len(mon.t)
        
        print(f"{e:<10.4f} | {e_out:<10.4f} | {spikes:<10} | {entropy:<10.4f}")

# Molecule representation of the cooling gel
gel_smiles = "CC(C(=O)NCC(O)CO)C"
mol = Chem.MolFromSmiles(gel_smiles)
if mol:
    print(f"\n[SYSTEM] Molecular scaffold validated: {gel_smiles}")

if __name__ == "__main__":
    simulate_neuro_metabolic_load(steps=6)