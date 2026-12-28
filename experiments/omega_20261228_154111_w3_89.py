import numpy as np

def calculate_evaporation_cycle():
    time_steps = np.arange(0, 10, 2)
    degradation_constant = 0.05
    spin_feedback_gain = 0.82
    
    headers = ["Time_ms", "Degradation_Rate", "Spin_Current_pA", "Stability_Index", "Evaporation_Efficiency", "Phase_State"]
    rows = []
    
    for t in time_steps:
        stability = 95 - (degradation_constant * t * 100) * (1 - spin_feedback_gain)
        efficiency = stability * 0.92
        
        row = [
            f"{t * 100}",
            f"{round(degradation_constant * t, 4)}",
            f"{round(15.5 + (t * 0.5), 2)}",
            f"{round(stability, 2)}",
            f"{round(efficiency, 2)}",
            "Fluid-Rigid_Fused"
        ]
        rows.append(row)
    
    # Print formatted table without pandas
    col_widths = [max(len(h), max(len(r[i]) for r in rows)) for i, h in enumerate(headers)]
    header_str = "  ".join(h.ljust(col_widths[i]) for i, h in enumerate(headers))
    print(header_str)
    print("-" * len(header_str))
    for row in rows:
        print("  ".join(val.ljust(col_widths[i]) for i, val in enumerate(row)))

calculate_evaporation_cycle()

print("\nMolecular Interface SMILES: O=C(O)c1ccccc1[Mo]S2")