import json
import glob
from huggingface_hub import snapshot_download

model_dir = snapshot_download(repo_id="projecte-aina/tts-ca-coqui-vits-multispeaker")
config_path = f"{model_dir}/model/config.json"
speakers_path = glob.glob(f"{model_dir}/model/speakers*.pth")[0]

with open(config_path, "r") as f:
    config = json.load(f)

# Busca i corregeix qualsevol referència a rutes absolutes antigues
def fix_paths(d):
    if isinstance(d, dict):
        for k, v in d.items():
            if isinstance(v, str) and "speakers" in k.lower() and v.endswith(".pth"):
                print(f"Corregint '{k}': {v} -> {speakers_path}")
                d[k] = speakers_path
            elif isinstance(v, (dict, list)):
                fix_paths(v)
    elif isinstance(d, list):
        for item in d:
            fix_paths(item)

fix_paths(config)

with open(config_path, "w") as f:
    json.dump(config, f, indent=4)

print("Config corregit.")
