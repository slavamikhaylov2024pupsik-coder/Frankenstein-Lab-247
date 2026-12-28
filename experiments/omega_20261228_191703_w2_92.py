import numpy as np

def simulate_entropic_oscillator(cycles=10):
    # Parameters for a self-degrading neural oscillator
    # Efficiency must be < 95% due to entropy production
    time = np.linspace(0, 10, cycles)
    state_memory = 0.5 + 0.4 * np.sin(time)
    degradation = 0.1 * np.random.rand(cycles)
    
    # Efficiency calculation (Energy_out / Energy_in)
    efficiency = 0.95 - (degradation * 0.5)
    conductance = 1.0 / (1.0 + degradation)
    
    # Manual table formatting to avoid pandas dependency
    header = f"{'Cycle':<8} | {'Memory':<10} | {'Degradation':<12} | {'Conductance':<12} | {'Efficiency':<10}"
    print(header)
    print("-" * len(header))
    
    for i in range(cycles):
        print(f"{i+1:<8} | {state_memory[i]:.4f}     | {degradation[i]:.4f}       | {conductance[i]*100:.2f} mS      | {efficiency[i]*100:.2f}%")

simulate_entropic_oscillator(6)

# SMILES representation of the organic interface
smiles_interface = "C1=CC=CC=C1[Si](O)(O)O" 
print(f"\nStabilizing Ligand SMILES: {smiles_interface}")