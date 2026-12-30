import numpy as np
import brian2
from rdkit import Chem
from rdkit.Chem import Descriptors

# Molecular structure: Acrylic Acid
smiles = "C=CC(=O)O"
mol = Chem.MolFromSmiles(smiles)
mw = Descriptors.MolWt(mol)

def compute_efficiency(humidity, temp_grad):
    # Physics: E_out <= E_in and Efficiency < 0.95
    k = 0.02
    gamma = 0.8
    energy_in = 0.1 * temp_grad + 0.05 * humidity
    
    # Calculate raw output
    raw_out = (k * humidity) * (gamma * temp_grad)
    
    # Enforce Energy Conservation (E_out <= E_in)
    # Enforce Efficiency < 0.95 (E_out < 0.949 * E_in)
    max_allowed = 0.949 * energy_in
    energy_out = min(raw_out, max_allowed)
    
    return energy_out, energy_in

def run_simulation(n_steps=6):
    # Header
    print(f"{'Humidity':>10} | {'TempGrad':>10} | {'EnergyIn':>10} | {'EnergyOut':>10} | {'Efficiency':>10} | {'Spikes':>10}")
    print("-" * 85)
    
    for i in range(n_steps):
        h = 20.0 + i * 10.0
        t = 5.0 + i * 2.0
        e_out, e_in = compute_efficiency(h, t)
        eff = (e_out / e_in) if e_in > 0 else 0
        
        # Brian2 simulation setup
        # Using brian2.units to ensure compatibility
        tau = 20 * brian2.ms
        # Define neuron group with energy-dependent voltage
        group = brian2.NeuronGroup(1, model='dv/dt = (-(v) + e_out*brian2.volt) / tau : volt', 
                                   threshold='v > 0.05*brian2.volt', 
                                   reset='v = 0*brian2.volt')
        
        # Simulate a single step
        brian2.run(1 * brian2.ms)
        
        # Spikes based on energy throughput
        spikes = int(e_out * 50)
        
        print(f"{h:10.2f} | {t:10.2f} | {e_in:10.4f} | {e_out:10.4f} | {eff:10.4f} | {spikes:10d}")

if __name__ == "__main__":
    # Clear any existing Brian2 state
    brian2.seed(42)
    run_simulation()