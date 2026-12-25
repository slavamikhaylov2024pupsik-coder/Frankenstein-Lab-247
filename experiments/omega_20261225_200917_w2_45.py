import numpy as np

def simulate_na_bioconcrete():
    # Constants for FePSe3-doped matrix
    # Efficiency is limited by lattice scattering (88%)
    efficiency = 0.88
    base_stiffness = 150.0  # GPa
    
    # Neural signal intensity (0 to 1)
    neural_input = np.linspace(0, 1, 10)
    
    # Magnetic transition effect (simplified phase shift)
    # The material stiffens as magnetic order is recovered
    def calculate_stiffness(signal):
        magnetic_gain = 25.0 * np.sin(signal * np.pi)
        return (base_stiffness + magnetic_gain) * efficiency

    print("Stress-Response Simulation for NA-BioConcrete:")
    print("Neural_Input | Effective_Stiffness (GPa)")
    
    for s in neural_input:
        stiffness = calculate_stiffness(s)
        print(f"{s:.2f}         | {stiffness:.2f}")

simulate_na_bioconcrete()