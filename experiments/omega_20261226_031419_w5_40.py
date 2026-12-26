import numpy as np
import pandas as pd

def calculate_cycle_efficiency():
    # Simulation of the Bio-Photonic cycle (Energy/Degradation balance)
    # E_out = (Gain_GaN * Metabolic_Rate) / Entropy_Loss
    stages = ['Phase_Lock', 'Bio_Degrade', 'GaN_Switch', 'Thermal_Sink', 'Photon_Output', 'System_Sync']
    
    # Constants based on D1 and D3 constraints
    gain_factor = 783.0 # Peak Gain from D1
    degradation_rate = np.linspace(0.1, 0.85, 6)
    
    data = []
    for i, stage in enumerate(stages):
        efficiency = (gain_factor * degradation_rate[i] / 1000.0) % 0.949 # Capping < 95%
        power_mw = 1200 * (1 - degradation_rate[i])
        data.append({'Stage': stage, 'Efficiency': round(efficiency, 3), 'Power_MW': round(power_mw, 2)})
    
    df = pd.DataFrame(data)
    print(df.to_string(index=False))

if __name__ == "__main__":
    calculate_cycle_efficiency()