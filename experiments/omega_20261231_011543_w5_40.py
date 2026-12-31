import numpy as np
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors

def validate_thermodynamics(input_energy, output_energy):
    assert output_energy <= input_energy, "Violation: E_out > E_in"
    efficiency = (output_energy / input_energy) * 100.0 if input_energy > 0 else 0.0
    assert efficiency < 95.0, "Violation: Efficiency exceeds 95% threshold"
    return efficiency

def simulate_hybrid_transducer(input_currents):
    # Constructing the organometallic ligand-receptor molecule (Ferrocene-alkaloid hybrid SMILES)
    smiles = "[Fe+2](C1=CC=CC=C1)(C2=CC=CC=C2)C3=CN=CC=C3"
    mol = Chem.MolFromSmiles(smiles)
    mw = Descriptors.MolWt(mol) if mol else 300.0
    
    # SNN parameters (Leaky Integrate-and-Fire with DoG filter approximation)
    v_rest = -65.0  # mV
    v_thresh = -50.0  # mV
    tau_m = 20.0  # ms
    dt = 0.1  # ms
    t_total = 100.0  # ms
    steps = int(t_total / dt)
    
    results = []
    
    for idx, I_in in enumerate(input_currents):
        v = v_rest
        spike_count = 0
        energy_in = I_in * t_total * 1e-9  # Joules equivalent proxy
        
        # Simulate membrane potential over time
        for _ in range(steps):
            # Difference-of-Gaussians (DoG) spatial kernel modulation factor
            dog_modulation = np.exp(-(_ * dt / 50.0)**2) - 0.5 * np.exp(-(_ * dt / 25.0)**2)
            effective_current = I_in * (1.0 + 0.2 * dog_modulation) * (mw / 300.0)
            
            dv = (-(v - v_rest) + effective_current * 10.0) / tau_m * dt
            v += dv
            
            if v >= v_thresh:
                spike_count += 1
                v = v_rest
                
        energy_out = spike_count * 1e-11 * (abs(v_thresh - v_rest))
        eff = validate_thermodynamics(max(energy_in, 1e-15), max(energy_out, 1e-18))
        
        results.append({
            "step": idx + 1,
            "I_in_nA": round(I_in, 3),
            "spikes": spike_count,
            "E_in_J": round(max(energy_in, 1e-15), 15),
            "E_out_J": round(max(energy_out, 1e-18), 15),
            "efficiency_pct": round(eff, 4)
        })
        
    return results

if __name__ == "__main__":
    sweep_currents = [0.1 + i * 0.18 for i in range(6)]
    simulation_data = simulate_hybrid_transducer(sweep_currents)
    
    print("Step | I_in (nA) | Spikes | E_in (J) | E_out (J) | Eff (%)")
    print("-" * 55)
    for row in simulation_data:
        print(f"{row['step']:4d} | {row['I_in_nA']:9.3f} | {row['spikes']:6d} | {row['E_in_J']:10.2e} | {row['E_out_J']:10.2e} | {row['efficiency_pct']:7.2f}")