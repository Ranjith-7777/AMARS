import pandas as pd
import numpy as np
from data_loader import load_dataset
from agents.repair_agents import get_numeric_agents
from agents.trust_agent import TrustAgent

trust_agent = TrustAgent()

for dataset, col in [("bank", "duration"), ("bank", "campaign"), ("heart", "chol")]:
    df_dirty = pd.read_csv(f"data/dirty/{dataset}_dirty.csv")
    agents   = get_numeric_agents()
    repaired = {name: agent.repair(df_dirty, col) for name, agent in agents.items()}
    scores   = {
        name: trust_agent.calculate_trust_score(df_dirty, rdf, col, name, all_repaired=repaired)
        for name, rdf in repaired.items()
    }
    print(f"\n{dataset}/{col} (skew={round(df_dirty[col].dropna().skew(),2)}):")
    for k, v in sorted(scores.items(), key=lambda x: -x[1]):
        print(f"  {k}: {v}")
