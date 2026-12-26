import numpy as np

def simulate_sot_neuron(n_neurons=6):
    beta_gain = 783.0 
    
    headers = ["Neuron_ID", "SOT_Input_mA", "Switch_Prob", "Gain_Factor", "Thermal_Noise_Rel", "Sys_Efficiency"]
    rows = []
    
    for i in range(n_neurons):
        i_sot = np.random.uniform(0.1, 1.2)
        switching_prob = 1 / (1 + np.exp(-(i_sot - 0.5) / 0.15))
        efficiency = min(0.94, (i_sot / beta_gain) * 1000)
        
        rows.append([
            str(i),
            str(round(i_sot, 3)),
            str(round(switching_prob, 4)),
            str(beta_gain),
            str(round(1 - switching_prob, 3)),
            str(round(efficiency, 2))
        ])
    
    return headers, rows

smiles = "[Mg+2].[N-3]n1c(C)nc2ccccc12" 

headers, rows = simulate_sot_neuron()
print("--- STOCHASTIC NEUROMORPHIC GA-N GATE PERFORMANCE ---")
print(f"{headers[0]:<12} | {headers[1]:<14} | {headers[2]:<13} | {headers[3]:<13} | {headers[4]:<18} | {headers[5]:<16}")
print("-" * 96)
for row in rows:
    print(f"{row[0]:<12} | {row[1]:<14} | {row[2]:<13} | {row[3]:<13} | {row[4]:<18} | {row[5]:<16}")

print("\nAgent SMILES core:", smiles)