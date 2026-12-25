import numpy as np

def simulate_energy_storage():
    # Efficiency is capped at 88% due to non-ideal interface trapping (D3)
    # Energy density in Joules per cubic meter
    volume = 1.0 
    initial_charge = 5000.0 
    leakage_rate = 0.05 
    
    # Simulate 24 hours of charge retention
    time_hours = np.linspace(0, 24, 25)
    efficiency = 0.88
    
    # Net energy considering interface losses
    energy_stored = initial_charge * efficiency * np.exp(-leakage_rate * time_hours)
    
    print(f"Energy Density Simulation (J/m^3):")
    for t, e in zip(time_hours, energy_stored):
        print(f"Time: {t:.1f}h | Energy: {e:.2f}J")

    # Power output based on membrane voltage capacity
    # P = V^2 / R_load
    v_interface = 1.2
    r_load = 50.0
    power_output = (v_interface**2 / r_load) * efficiency
    
    print(f"\nSteady State Power Output per cell: {power_output:.4f}W")
    print(f"System Efficiency: {efficiency * 100:.1f}%")

if __name__ == "__main__":
    simulate_energy_storage()