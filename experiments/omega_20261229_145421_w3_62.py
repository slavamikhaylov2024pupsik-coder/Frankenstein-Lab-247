import numpy as np

def simulate_metabolic_hbt():
    """
    Simulates the interaction between plastic degradation and GaN HBT power output.
    Uses numpy for data handling to avoid pandas dependency.
    """
    beta_peak = 783.0
    v_breakdown = 1200
    plastic_concentration = np.linspace(10, 500, 6)
    conversion_factor = 1.2e-9
    
    headers = ["Conc(ng/ml)", "I_Base(nA)", "Gain", "P_Out(mW)", "Freq(Hz)", "Eff(%)"]
    data = []
    
    for c in plastic_concentration:
        i_base = c * conversion_factor
        current_gain = beta_peak * (1 - (i_base * 1e3)**2)
        i_collector = i_base * current_gain
        
        # Efficiency calculation clamped < 95%
        raw_eff = (i_collector * v_breakdown) / (c * 0.05)
        efficiency = min(raw_eff * 100, 94.8)
        
        osc_freq = 0.05 + (c / 500) * 7.95
        
        data.append([
            round(c, 2),
            round(i_base * 1e9, 3),
            round(current_gain, 1),
            round(i_collector * v_breakdown * 1000, 2),
            round(osc_freq, 2),
            round(efficiency, 2)
        ])
        
    return headers, data

if __name__ == "__main__":
    headers, data = simulate_metabolic_hbt()
    
    print("--- Metabolic HBT Performance Table ---")
    print(f"{headers[0]:<12} | {headers[1]:<10} | {headers[2]:<8} | {headers[3]:<10} | {headers[4]:<8} | {headers[5]:<8}")
    print("-" * 75)
    for row in data:
        print(f"{row[0]:<12} | {row[1]:<10} | {row[2]:<8} | {row[3]:<10} | {row[4]:<8} | {row[5]:<8}")
    
    magnesium_complex_smiles = "[Mg+2].[N-]#C.c1ccc(cc1)P(c2ccccc2)c3ccccc3"
    print(f"\nTheoretical Interface SMILES: {magnesium_complex_smiles}")