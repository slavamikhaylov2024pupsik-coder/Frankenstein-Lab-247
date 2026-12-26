import numpy as np

def simulate_nafa_cycle(iterations=10):
    efficiency_base = 0.94
    header = f"{'Cycle':<8} | {'Degradation':<12} | {'Efficiency %':<12} | {'Power (uW)':<12} | {'Stability':<10}"
    print(header)
    print("-" * len(header))
    
    for i in range(1, iterations + 1):
        degradation_rate = 0.05 * np.log(i + 1)
        spin_torque_efficiency = efficiency_base - (degradation_rate * 0.2)
        power_density = (100 * (1 - degradation_rate)) / (1 + 0.1 * i)
        stability = 0.99 - (degradation_rate * 0.5)
        
        print(f"{i:<8} | {round(degradation_rate, 4):<12} | {round(spin_torque_efficiency * 100, 2):<12} | {round(power_density, 2):<12} | {round(stability, 4):<10}")

simulate_nafa_cycle(6)

smiles_interface = "C1=C[N+](=C(N1)C)CCCCCCCCCC[N+]2=CC=CC2"
print(f"\nInterface Polymer SMILES: {smiles_interface}")