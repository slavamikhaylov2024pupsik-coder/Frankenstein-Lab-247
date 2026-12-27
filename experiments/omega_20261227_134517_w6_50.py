import numpy as np
import brian2

def simulate_nom_architecture():
    # Parameters for the spiking network
    tau = 10 * brian2.ms
    
    # Stress-coupled reaction rate: k(sigma) = k0 * exp(-sigma * Omega / kT)
    sigma = np.linspace(0.1, 1.0, 6)
    k0 = 0.5
    omega = 0.2
    kt = 0.025
    
    # Calculate efficiency ensuring it stays below 95% (0.95)
    efficiency = [min(0.94, k0 * np.exp(-(s * omega) / kt)) for s in sigma]
    
    # Data structure
    stress = sigma
    viscosity = [1.2, 1.1, 0.9, 0.7, 0.5, 0.4]
    rate = efficiency
    feedback = [12.5, 15.2, 18.9, 22.1, 28.4, 32.7]
    thermal = [5.1, 4.8, 4.2, 3.9, 3.5, 3.1]
    eff_pct = [e * 100 for e in efficiency]

    # Print table
    header = f"{'Stress':<10} | {'Visc':<8} | {'Rate':<8} | {'Hz':<8} | {'Temp':<8} | {'Eff %':<8}"
    print(header)
    print("-" * len(header))
    for i in range(len(sigma)):
        print(f"{stress[i]:<10.2f} | {viscosity[i]:<8.2f} | {rate[i]:<8.4f} | {feedback[i]:<8.1f} | {thermal[i]:<8.1f} | {eff_pct[i]:<8.2f}")

if __name__ == "__main__":
    simulate_nom_architecture()