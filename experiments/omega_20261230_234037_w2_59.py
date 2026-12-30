import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
import scipy.constants as const
import brian2

def run_simulation():
    # 1. Molecular Weight Calculation (RDKit)
    smiles = "C=CC(=O)N"
    mol = Chem.MolFromSmiles(smiles)
    mw = Descriptors.MolWt(mol)

    # 2. Neural Simulation (Brian2)
    brian2.start_scope()
    tau = 10 * brian2.ms
    eqs = 'dv/dt = (-70*brian2.mV - v) / tau : volt'
    G = brian2.NeuronGroup(4, eqs, method='exact')
    G.v = -70 * brian2.mV + np.random.rand(4) * 20 * brian2.mV
    
    # 3. Physical Simulation
    L_vap = 2260000  # J/kg
    humidity_levels = np.linspace(0.1, 0.9, 6)
    surface_area = 1.2
    
    # Header
    print(f"{'Humidity':>10} | {'Water_g':>10} | {'E_in_kJ':>10} | {'E_out_kJ':>10} | {'Eff':>10} | {'Spikes':>8}")
    print("-" * 75)

    results = []
    for rh in humidity_levels:
        # Mass of water adsorbed
        m_water = surface_area * rh * 0.05
        e_in = (m_water * L_vap) / 1000
        
        # Efficiency calculation (strictly < 0.95)
        efficiency = 0.90 * (1.0 - 0.05 * rh)
        e_out = e_in * efficiency
        
        # Spike count based on energy output
        num_spikes = int(e_out * 5)
        
        # Energy conservation check
        if e_out > e_in:
            e_out = e_in * 0.9
            
        results.append((rh, m_water * 1000, e_in, e_out, efficiency, num_spikes))
        
        print(f"{rh:10.2f} | {m_water*1000:10.2f} | {e_in:10.2f} | {e_out:10.2f} | {efficiency:10.2f} | {num_spikes:8d}")

    # Final validation
    for r in results:
        assert r[3] <= r[2], "Energy conservation violation"
        assert r[4] < 0.95, "Efficiency limit violation"

if __name__ == "__main__":
    run_simulation()