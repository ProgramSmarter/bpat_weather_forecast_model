import pandas as pd
df = pd.read_parquet("data/raw/bpat_fuel_type.parquet")
wide = df.pivot(index = "period", columns = "fueltype", values = "value").fillna(0)

clean = wide.clip(lower=0)
EMISSION_FACTORS = {
    "NG": 490,   # Natural gas
    "OTH": 300,  # Mixed "other" (assumption)
    "SNB": 50,   # Solar + battery (rough estimate)
    "SUN": 45,   # Utility solar
    "WAT": 24,   # Hydro
    "NUC": 12,   # Nuclear
    "WND": 11,   # Wind
}

total_gen = clean.sum(axis=1)
total_emissions = 0

for fuel, ef in EMISSION_FACTORS.items():
    total_emissions += clean[fuel] * ef

clean["total_mwh"] = total_gen

clean["carbon_intensity"] = total_emissions / total_gen

clean.to_parquet("data/processed/bpat_hourly.parquet")

print(clean.describe())
print(clean["carbon_intensity"].idxmin())
print(clean["carbon_intensity"].idxmax())