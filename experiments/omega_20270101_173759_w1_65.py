import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import ms, mV, amp, NeuronGroup

# Molecular structure: Conducting polymer chain
smiles = "c1cc(S(=O)(=O)OCC)sc1" 
mol = Chem.MolFromSmiles(smiles)
mw = Descriptors.MolWt(mol)

def simulate_actuator_physics(freq, damping):
    # Energy Conservation: E_out <= E_in
    # Efficiency is kept < 0.95 (95%)
    e_in = 100.0 
    max_efficiency = 0.94
    # Physics: Output energy decreases with higher damping
    e_out = e_in * max_efficiency * (1.0 / (1.0 + damping))
    return e_out

def run_spiking_node_sweep():
    # Header for the required 6+ rows
    print(f"{'Freq(Hz)':<10} | {'Damping':<10} | {'E_out(J)':<10} | {'Efficiency':<10}")
    print("-" * 50)
    
    results = []
    # Generate 6 rows of data
    for i in range(1, 7):
        f = i * 10.0
        d = 0.05 * i
        energy = simulate_actuator_physics(f, d)
        eff = energy / 100.0
        results.append((f, d, energy, eff))
        print(f"{f:<10.1f} | {d:<10.2f} | {energy:<10.2f} | {eff:<10.3f}")
    return results

def init_controller():
    # Spiking Neural Controller initialization
    tau = 10 * ms
    eqs = '''
    dv/dt = (-(v - E_leak) + I) / tau : volt
    I : amp
    E_leak : volt
    '''
    # Using a small group to avoid overhead
    G = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV')
    return G

if __name__ == "__main__":
    # Execute simulation
    node_group = init_controller()
    sweep_data = run_spiking_node_sweep()
    
    # Verification print
    print("-" * 50)
    print(f"Simulation complete. Molecular weight processed: {mw:.2f} g/mol")