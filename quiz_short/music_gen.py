import sys, torch, time, scipy.io.wavfile as wf
from transformers import AutoProcessor, MusicgenForConditionalGeneration
torch.set_num_threads(4)
out = sys.argv[1]
name = "facebook/musicgen-medium"
proc = AutoProcessor.from_pretrained(name)
model = MusicgenForConditionalGeneration.from_pretrained(name)
prompts = {
 "t1_ukulele": "happy upbeat ukulele vlog background music, hand claps, whistling melody, glockenspiel, bouncy bass, 120 bpm, cheerful, fun, kids",
 "t2_funky": "energetic funky pop background music for unboxing video, groovy bass, punchy drums, claps, bright synth stabs, 118 bpm, catchy and fun",
 "t3_edm": "playful upbeat electronic pop for youtube shorts, bouncy synth bass, plucky lead, four on the floor kick, claps, 128 bpm, happy energetic",
 "t4_cartoon": "silly cartoon comedy music, pizzicato strings, bassoon, xylophone, quirky bouncy rhythm, 125 bpm, funny and playful game show",
 "t5_gameshow": "exciting game show quiz music, upbeat brass stabs, funky drums, electric bass, tension and fun, 122 bpm",
}
for k, p in prompts.items():
    t = time.time()
    inp = proc(text=[p], padding=True, return_tensors="pt")
    torch.manual_seed(7)
    audio = model.generate(**inp, do_sample=True, guidance_scale=3.0, max_new_tokens=int(24 * 50))
    sr = model.config.audio_encoder.sampling_rate
    wf.write(f"{out}/{k}.wav", sr, audio[0, 0].numpy())
    print("ok", k, round(time.time() - t), "s", flush=True)
