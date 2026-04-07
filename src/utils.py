import yaml
from pathlib import Path

def load_config(config_path: str):
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def get_project_root():
    return Path(__file__).resolve().parent.parent

