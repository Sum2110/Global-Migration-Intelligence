from src.clean_data import run_cleaning
from src.integrate_features import run_integration
from src.eda_analysis import run_eda
from src.train_models import run_ml_pipeline

def main():
    print("[1/4] Cleaning raw UN DESA, World Bank & KNOMAD datasets...")
    run_cleaning()
    print("[2/4] Integrating panels & engineering features...")
    run_integration()
    print("[3/4] Running statistical analysis...")
    run_eda()
    print("[4/4] Training Random Forest models & generating 2024-2029 projections...")
    run_ml_pipeline()
    print("SUCCESS: All datasets, models, and projections generated!")

if __name__ == "__main__":
    main()
