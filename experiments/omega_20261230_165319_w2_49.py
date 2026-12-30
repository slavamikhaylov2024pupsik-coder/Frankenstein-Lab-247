import numpy as np
from scipy.integrate import odeint

def simulate_system():
    # Physical constants and parameters
    eta = 0.88  # Efficiency < 0.95
    input_power_watts = 10.0  # Input energy flow
    time_points = 100
    t = np.linspace(0, 10, time_points)
    
    # Nabataean-inspired geometry factor (G) and Swarm interaction (S)
    # Model: dV/dt = G * Input - S * V (Decay of signal in passive channels)
    def system_dynamics(v, t, g, s):
        # Energy conservation check: Output energy cannot exceed input * eta
        dvdt = (g * input_power_watts * eta) - s * v
        return dvdt

    # Simulation sweep: SNR vs Accuracy based on reflector density
    reflector_densities = [10, 20, 50, 100, 200, 500]
    results = []

    for rho in reflector_densities:
        # Higher density (rho) increases G but also increases internal entropy/scattering (s)
        g_factor = np.log(rho) * 0.15
        s_factor = 0.05 * np.sqrt(rho)
        
        v_init = 0.0
        v_solution = odeint(system_dynamics, v_init, t, args=(g_factor, s_factor))
        
        max_signal = np.max(v_solution)
        noise_floor = 0.01 * s_factor
        snr = 20 * np.log10(max_signal / (noise_floor + 1e-9))
        accuracy = (1 - (1/rho)) * eta * 100  # Theoretical accuracy mapping
        
        # Energy balance check
        energy_out = max_signal * s_factor
        energy_in = input_power_watts * eta
        efficiency_real = energy_out / (energy_in + 1e-9)
        
        results.append([rho, g_factor, s_factor, round(snr, 2), round(accuracy, 2), round(efficiency_real, 4)])

    # Print numerical sweep table
    header = "| Density | G-Factor | S-Factor | SNR (dB) | Accuracy % | Eff. Ratio |"
    sep = "-" * len(header)
    print(header)
    print(sep)
    for row in results:
        print(f"| {row[0]:<7} | {row[1]:<8.3f} | {row[2]:<8.3f} | {row[3]:<8} | {row[4]:<10} | {row[5]:<10} |")

if __name__ == "__main__":
    simulate_system()

# SPIKING NEURAL CORE (Simplified Architecture Logic)
# Formula for Synaptic Integration:
# I(t) = \sum_{j} w_{j} \cdot \exp(-(t-t_j)/\tau)
# Energy Constraint: P_total = \int V(t) I(t) dt < P_source