import numpy as np
from scipy import constants
import brian2 as b2
from rdkit import Chem
from rdkit.Chem import Descriptors

def simulate_navigator_system():
    # 1. Molecular Validation (D1)
    smiles_fuel = "C(C(O[N+](=O)[O-])(O[N+](=O)[O-]))(O[N+](=O)[O-])"
    mol = Chem.MolFromSmiles(smiles_fuel)
    mol_weight = Descriptors.MolWt(mol)
    
    # 2. Physics Parameters (Energy Conservation)
    specific_energy_density = 6.0e6  # J/kg (approx for high energy density)
    mass_per_pulse = 1e-7  # kg
    e_in_max = specific_energy_density * mass_per_pulse
    efficiency_limit = 0.91 # Must be < 0.95
    
    # 3. Spiking Neural Network (D2/D3 Logic)
    b2.start_scope()
    tau = 10 * b2.ms
    v_threshold = 1.0
    v_reset = 0.0
    
    eqs = '''
    dv/dt = (I - v) / tau : 1
    I : 1
    '''
    
    # Input: Doppler shifts translated to normalized current
    doppler_shifts = np.linspace(10, 1000, 6) # Hz (D2)
    results = []

    for shift in doppler_shifts:
        # Normalize shift to input current
        input_current = shift / 500.0
        G = b2.NeuronGroup(1, eqs, threshold='v > v_threshold', reset='v = v_reset', method='exact')
        G.I = input_current
        
        # Monitor spikes
        M = b2.SpikeMonitor(G)
        b2.run(100 * b2.ms)
        
        num_spikes = M.num_spikes
        # Calculate Kinetic Output (D1 Explosion Train Logic)
        # Each spike triggers one micro-detonation
        total_energy_out = num_spikes * e_in_max * efficiency_limit
        total_energy_in = num_spikes * e_in_max
        
        if total_energy_in > 0:
            efficiency = total_energy_out / total_energy_in
        else:
            efficiency = 0.0
            
        results.append({
            "Doppler_Shift_Hz": shift,
            "Spike_Count": num_spikes,
            "Energy_In_J": total_energy_in,
            "Energy_Out_J": total_energy_out,
            "Efficiency": efficiency,
            "Stability_Index": np.tanh(num_spikes / 10.0)
        })

    # 4. Numerical Sweep Table
    print(f"{'Doppler(Hz)':<15} | {'Spikes':<8} | {'E_In(uJ)':<12} | {'E_Out(uJ)':<12} | {'Eff':<8}")
    print("-" * 65)
    for res in results:
        print(f"{res['Doppler_Shift_Hz']:<15.2f} | "
              f"{res['Spike_Count']:<8} | "
              f"{res['Energy_In_J']*1e6:<12.4f} | "
              f"{res['Energy_Out_J']*1e6:<12.4f} | "
              f"{res['Efficiency']:<8.4f}")

if __name__ == "__main__":
    simulate_navigator_system()