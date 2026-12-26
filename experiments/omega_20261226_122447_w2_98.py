import numpy as np

def calculate_kbs_efficiency():
    # Model parameters: Degradation (D), Energy Harvest (E), Recovery (R)
    # Energy conversion efficiency < 95%
    plastic_concentration = np.linspace(10, 100, 6) # mg/L
    
    # Header
    header = f"{'Plastic_mg_L':<15} | {'Degradation_mg_h':<18} | {'Volts':<8} | {'Harvest_mW':<12} | {'Efficiency':<10}"
    print(header)
    print("-" * len(header))
    
    for c in plastic_concentration:
        # P_in = power from plastic degradation
        p_in = c * 0.085 
        # Efficiency drop due to entropy and heat loss
        eff = 0.95 - (c / 1000) 
        p_out = p_in * eff
        
        row = f"{c:<15.1f} | {c * 0.12:<18.2f} | {0.45 + (c * 0.002):<8.3f} | {round(p_out, 2):<12.2f} | {round(eff, 4):<10.4f}"
        print(row)

calculate_kbs_efficiency()

# SMILES for Algal-polymer synthetic monomer
smiles_monomer = "c1ccc(C=C)cc1"
print(f"\nSynthetic Monomer SMILES: {smiles_monomer}")