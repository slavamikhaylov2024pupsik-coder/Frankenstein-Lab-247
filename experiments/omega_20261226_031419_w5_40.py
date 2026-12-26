import numpy as np

def calculate_cycle_efficiency():
    # Simulation of the Bio-Photonic cycle (Energy/Degradation balance)
    # E_out = (Gain_GaN * Metabolic_Rate) / Entropy_Loss
    stages = ['Phase_Lock', 'Bio_Degrade', 'GaN_Switch', 'Thermal_Sink', 'Photon_Output', 'System_Sync']
    
    # Constants based on D1 and D3 constraints
    gain_factor = 783.0 # Peak Gain from D1
    degradation_rate = np.linspace(0.1, 0.85, 6)
    
    # Header
    print(f"{'Stage':<15} | {'Efficiency':<10} | {'Power_MW':<10}")
    print("-" * 40)
    
    for i, stage in enumerate(stages):
        efficiency = (gain_factor * degradation_rate[i] / 1000.0) % 0.949 # Capping < 95%
        power_mw = 1200 * (1 - degradation_rate[i])
        
        # Print formatted row
        print(f"{stage:<15} | {round(efficiency, 3):<10} | {round(power_mw, 2):<10}")

if __name__ == "__main__":
    calculate_cycle_efficiency()