import numpy as np

def simulate_thermal_regulation():
    # Constants for FePSe3 transition physics
    transition_temp = 112.0 # Neel temperature in Kelvin
    surface_area = 1.5 # m^2 of smart textile
    base_emissivity = 0.85
    
    # Simulate body heat flux vs phase transition efficiency
    # Efficiency is limited by latent heat dissipation (max 92%)
    t_environment = np.linspace(200, 350, 10)
    efficiency = 0.92
    
    # Calculate heat transfer coefficient based on magnetic state
    # Below T_neel, high IR reflection; above, high absorption
    def get_thermal_state(t):
        state = 1 / (1 + np.exp(-(t - transition_temp) / 5.0))
        return state * efficiency

    print("Spectra-Weave Performance Simulation:")
    print("Temp(K) | Thermal_Mitigation_Factor")
    for t in t_environment:
        mitigation = get_thermal_state(t)
        print(f"{t:.1f}    | {mitigation:.4f}")

if __name__ == "__main__":
    simulate_thermal_regulation()