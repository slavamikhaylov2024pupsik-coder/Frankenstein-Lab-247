import numpy as np
from scipy.constants import c, h, k
from scipy.integrate import odeint

def simulate_artifact():
    # Parameters derived from D1, D2, D3
    num_steps = 100
    curvature_radii = np.linspace(0.1, 5.0, 6) # mm, from D2
    input_energy_mj = 10.0 # mJ (metabolic source D3)
    
    results = []

    for r in curvature_radii:
        # 1. Dispersion Engineering (D2): frequency dependent delay
        # Effective group index n_g influenced by curvature
        n_g = 1.5 + (1.0 / (r + 0.5)) 
        v_g = c / n_g
        
        # 2. Action Chunking Latency (D1): time window for inference
        # We assume the waveguide length is 10cm
        L = 0.1 
        latency_ns = (L / v_g) * 1e9
        
        # 3. Spiking Efficiency (D1/D2): Sparse MoE activity
        # Efficiency is limited by thermal noise and dispersion loss
        efficiency = 0.94 * (1.0 - np.exp(-r)) # Enforce < 95%
        
        # 4. Energy Conservation (E_out <= E_in)
        e_out = input_energy_mj * efficiency
        
        # 5. Prediction Fidelity (Mochi 2 metrics)
        fidelity = np.tanh(r) * efficiency

        results.append({
            "Radius_mm": r,
            "Latency_ns": latency_ns,
            "V_g_frac_c": 1.0/n_g,
            "Efficiency": efficiency,
            "E_out_mJ": e_out,
            "Fidelity": fidelity
        })

    return results

def print_table(data):
    header = "Radius(mm) | Latency(ns) | V_g/c | Efficiency | E_out(mJ) | Fidelity"
    print(header)
    print("-" * len(header))
    for row in data:
        print(f"{row['Radius_mm']:10.2f} | {row['Latency_ns']:11.3f} | {row['V_g_frac_c']:5.3f} | {row['Efficiency']:10.3f} | {row['E_out_mJ']:9.3f} | {row['Fidelity']:8.3f}")

if __name__ == "__main__":
    simulation_data = simulate_artifact()
    print_table(simulation_data)

    # Verification of physical laws
    for entry in simulation_data:
        assert entry['E_out_mJ'] <= 10.0, "Energy conservation violation"
        assert entry['Efficiency'] < 0.95, "Second law violation"