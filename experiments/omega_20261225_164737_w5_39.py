import numpy as np
from scipy.integrate import trapezoid

def simulate_ebm_memristor():
    # Model parameters for organic-doped SiC-TiO2 memristor
    # Efficiency is limited by ionic mobility in organic matrix ( < 95% )
    v = np.linspace(-2.0, 2.0, 100)
    alpha = 0.88 # Efficiency factor of ion trapping
    
    # Memristive current model based on interface state occupancy
    # I = alpha * V * exp(beta * state)
    state = np.tanh(v)
    current = alpha * v * (1 + 0.5 * state)
    
    # Calculate power dissipation
    power = np.abs(v * current)
    efficiency = np.mean(current) / (np.max(current) + 1e-6)
    
    print("Memristor Performance Metrics:")
    print(f"Max Conductance (S): {np.max(current[v != 0]/v[v != 0]):.4f}")
    print(f"System Efficiency: {efficiency * 100:.2f} %")
    print(f"Total simulated charge transit (Coulombs): {trapezoid(y=current, x=v):.4f}")

if __name__ == "__main__":
    simulate_ebm_memristor()