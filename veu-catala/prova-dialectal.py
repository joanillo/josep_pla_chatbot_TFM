# per tal de què funcioni el codi s'ha d'activar veu-catala/venv
import glob
from huggingface_hub import snapshot_download
from TTS.utils.synthesizer import Synthesizer

# Baixa el model (només cal la primera vegada, es queda en cau)
model_dir = snapshot_download(repo_id="projecte-aina/tts-ca-coqui-vits-multispeaker")

# Localitza els fitxers dins la carpeta "model"
config_path = f"{model_dir}/model/config.json"
speakers_path = glob.glob(f"{model_dir}/model/speakers*.pth")[0]
checkpoint_candidates = [
    p for p in glob.glob(f"{model_dir}/model/*.pth")
    if "speakers" not in p
]
model_path = checkpoint_candidates[0]

print("Checkpoint:", model_path)
print("Config:", config_path)
print("Speakers:", speakers_path)

#synthesizer = Synthesizer(
#    model_path, config_path, speakers_path, None, None, None,
#    use_cuda=True,
#)

synthesizer = Synthesizer(
    tts_checkpoint=model_path,
    tts_config_path=config_path,
    tts_speakers_file=speakers_path,
    use_cuda=True,
)

# Mostra els parlants disponibles
# print("Parlants disponibles:", synthesizer.tts_model.speaker_manager.speaker_names[:10])
print("Parlants disponibles:", synthesizer.tts_model.speaker_manager.speaker_names)

text = "Bon dia! Això és una prova de síntesi de veu en català."
text = "Bon dia, avui fa molt bon temps. Anirem al poble a comprar fruita i després tornarem a casa."
# speaker = synthesizer.tts_model.speaker_manager.speaker_names[15]
#for i, voice in enumerate(synthesizer.tts_model.speaker_manager.speaker_names):
#    wav = synthesizer.tts(text, speaker_name=voice)
#    synthesizer.save_wav(wav, f"/home/joan/projectes/prova_tts-ca-coqui-vits-multispeaker-{i}-{voice}.wav")

speaker = synthesizer.tts_model.speaker_manager.speaker_names[833]
wav = synthesizer.tts(text, speaker_name=speaker)
synthesizer.save_wav(wav, "/home/joan/projectes/prova_tts-ca-coqui-vits-multispeaker-mar.wav")

speaker = synthesizer.tts_model.speaker_manager.speaker_names[834]
wav = synthesizer.tts(text, speaker_name=speaker)
synthesizer.save_wav(wav, "/home/joan/projectes/prova_tts-ca-coqui-vits-multispeaker-ona.wav")

speaker = synthesizer.tts_model.speaker_manager.speaker_names[835]
wav = synthesizer.tts(text, speaker_name=speaker)
synthesizer.save_wav(wav, "/home/joan/projectes/prova_tts-ca-coqui-vits-multispeaker-pau.wav")

speaker = synthesizer.tts_model.speaker_manager.speaker_names[836]
wav = synthesizer.tts(text, speaker_name=speaker)
synthesizer.save_wav(wav, "/home/joan/projectes/prova_tts-ca-coqui-vits-multispeaker-pep.wav")

speaker = synthesizer.tts_model.speaker_manager.speaker_names[837]
wav = synthesizer.tts(text, speaker_name=speaker)
synthesizer.save_wav(wav, "/home/joan/projectes/prova_tts-ca-coqui-vits-multispeaker-pol.wav")

speaker = synthesizer.tts_model.speaker_manager.speaker_names[838]
wav = synthesizer.tts(text, speaker_name=speaker)
synthesizer.save_wav(wav, "/home/joan/projectes/prova_tts-ca-coqui-vits-multispeaker-teo.wav")

speaker = synthesizer.tts_model.speaker_manager.speaker_names[839]
wav = synthesizer.tts(text, speaker_name=speaker)
synthesizer.save_wav(wav, "/home/joan/projectes/prova_tts-ca-coqui-vits-multispeaker-uri.wav")


print("Fet! Genera't: prova_15.wav")
print("Generats fitxers")