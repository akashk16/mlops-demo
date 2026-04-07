from src.utils import load_config, get_project_root

def test_load_config():
    root = get_project_root()
    cfg = load_config(str(root / 'configs/trainconfig.yaml'))
    assert 'epochs' in cfg
    assert cfg['epochs'] > 0

