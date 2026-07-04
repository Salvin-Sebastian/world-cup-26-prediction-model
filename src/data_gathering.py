import os
import subprocess
import zipfile

def run_command(command):
    print(f"Running: {command}")
    subprocess.run(command, shell=True, check=True)

def gather_data():
    os.makedirs("data", exist_ok=True)
    
    # 1. StatsBomb Open Data
    print("Fetching StatsBomb Open Data...")
    if not os.path.exists("data/open-data"):
        run_command("git clone https://github.com/statsbomb/open-data.git data/open-data")
    else:
        print("StatsBomb data already exists.")

    # Kaggle datasets require kaggle API configured
    print("Fetching Kaggle datasets...")
    kaggle_datasets = [
        "martj42/international-football-results-from-1872-to-2017",
        "rauffauzanrambe/fifa-world-cup-2026-player-performance-dataset"
    ]
    
    for dataset in kaggle_datasets:
        dataset_name = dataset.split("/")[1]
        if not os.path.exists(f"data/{dataset_name}.zip") and not os.path.exists(f"data/{dataset_name}"):
            try:
                run_command(f"kaggle datasets download -d {dataset} -p data")
                # Unzip
                zip_path = f"data/{dataset_name}.zip"
                if os.path.exists(zip_path):
                    print(f"Unzipping {zip_path}...")
                    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                        zip_ref.extractall(f"data/{dataset_name}")
            except subprocess.CalledProcessError:
                print(f"Failed to download {dataset}. Ensure Kaggle API is configured.")
        else:
            print(f"Dataset {dataset_name} already exists.")

if __name__ == "__main__":
    gather_data()
