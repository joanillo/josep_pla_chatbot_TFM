import argparse, torch, soundfile as sf
from matcha.models.matcha_tts import MatchaTTS
from matcha.text import text_to_sequence
from matcha.utils.utils import intersperse
from vocos import Vocos

ap = argparse.ArgumentParser()
ap.add_argument("text", nargs="?", default="Bon dia, aquesta és la meva veu sintètica.")
ap.add_argument("--output_file", default="joan.wav")
args = ap.parse_args()
text = args.text
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = MatchaTTS.from_hparams("model_joan/config.yaml")
model.load_state_dict(torch.load("model_joan/pytorch_model.bin", map_location=dev))
model.to(dev).eval()
vocoder = Vocos.from_pretrained("projecte-aina/alvocat-vocos-22khz", device=dev).to(dev).eval()

with torch.inference_mode():
    x = torch.tensor(intersperse(text_to_sequence(text, ["basic_cleaners"]), 0), device=dev)[None]
    out = model.synthesise(x, torch.tensor([x.shape[-1]], device=dev), n_timesteps=20,
                           temperature=0.7, spks=torch.tensor([15], device=dev), length_scale=0.9,
                           sway_sampling_coef=-1.0)
    audio, _ = vocoder.decode(out["mel"])

sf.write(args.output_file, audio.float().cpu().squeeze().numpy(), 22050)
print(f"Desat a {args.output_file}")
