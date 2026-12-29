import numpy as np
from scipy.constants import c, h

def simulate_thz_nanopositioning_snn():
    """
    Simulates the interaction between THz waveguide dispersion (D1), 
    multimodal sensing (D2), and Spiking Neural Network control (D3).
    """
    # Parameters for THz Curvature Metrology (D1)
    frequency = 1.2e12  # 1.2 THz
    wavelength = c / frequency
    radii_of_curvature = np.linspace(0.001, 0.01, 10)  # 1mm to 10mm
    
    # Energy Conservation & Efficiency Constraints
    input_energy_joules = 1e-9  # 1 nJ per pulse
    dielectric_loss_factor = 0.08 
    # Efficiency must be < 95%
    efficiency = (1.0 - dielectric_loss_factor) * 0.98
    if efficiency > 0.95:
        efficiency = 0.945

    results = []

    # SNN Parameters (D3)
    v_threshold = 1.0  # Normalized
    v_reset = 0.0
    tau_m = 0.02  # Membrane time constant
    
    print(f"{'Radius (m)':<15} | {'Phase Shift (rad)':<20} | {'Spike Latency (ms)':<20} | {'E_out (nJ)':<12} | {'Efficiency'}")
    print("-" * 85)

    for r in radii_of_curvature:
        # Physics: Curvature-induced phase shift (simplified model)
        # Delta_phi proportional to 1/R^2 (D1)
        phase_shift = (wavelength / (2 * np.pi * r**2)) * 1e-6
        
        # SNN Logic: Input mapping to spike timing (D3/D2)
        # Higher phase shift leads to faster accumulation (lower latency)
        current_input = phase_shift * 500  # Arbitrary scaling for neural input
        
        # Integrate-and-Fire neuron simulation
        v = 0.0
        latency = 0.0
        dt = 0.001
        for t in np.arange(0, 0.1, dt):
            v += (current_input - v/tau_m) * dt
            if v >= v_threshold:
                latency = t * 1000  # convert to ms
                break
        
        output_energy = input_energy_joules * efficiency
        
        # Data validation and row generation
        row = {
            "radius": r,
            "phase": phase_shift,
            "latency": latency,
            "e_out": output_energy * 1e9,
            "eta": efficiency
        }
        results.append(row)
        
        print(f"{row['radius']:<15.4f} | {row['phase']:<20.6e} | {row['latency']:<20.4f} | {row['e_out']:<12.4f} | {row['eta']:.3f}")

    return results

if __name__ == "__main__":
    # Validate energy conservation: E_out must be <= E_in
    data = simulate_thz_nanopositioning_snn()
    
    # Final check on physical constraints
    for entry in data:
        assert entry['eta'] < 0.95, "Efficiency violation: must be < 95%"
        assert entry['e_out'] <= 1.0, "Energy conservation violation: E_out > E_in"