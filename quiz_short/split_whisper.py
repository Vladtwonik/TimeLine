"""split_whisper.py SRC.wav OUTDIR "line1|line2|..." [tempo]
Режет фразы по таймкодам слов Whisper, ужимает паузы, пишет l{i}.wav (22050) и words.json."""
import sys, json, subprocess, re, numpy as np, soundfile as sf
from faster_whisper import WhisperModel
src, out, lines = sys.argv[1], sys.argv[2], sys.argv[3].split("|")
tempo = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0
raw = subprocess.run(["ffmpeg","-loglevel","error","-i",src,"-ar","16000","-ac","1","-f","f32le","-"],capture_output=True).stdout
a16 = np.frombuffer(raw, np.float32)
m = WhisperModel("small", device="cpu", compute_type="int8")
segs, _ = m.transcribe(a16, language="ru", word_timestamps=True)
words = [(w.word.strip(), w.start, w.end) for s in segs for w in s.words]
print(" ".join(f"{w}[{s:.2f}]" for w, s, e in words))
norm = lambda x: re.sub(r"[^а-яёa-z0-9]", "", x.lower())
# начало каждой фразы: ищем первое слово фразы по порядку
import os
starts = [0.0]; wi = 0
if os.environ.get("STARTS"):
    starts = [float(x) for x in os.environ["STARTS"].split(",")]
for ln in (lines[1:] if not os.environ.get("STARTS") else []):
    first = norm(ln.split()[0])
    while wi < len(words) and not norm(words[wi][0]).startswith(first[:4]): wi += 1
    if wi >= len(words): raise SystemExit(f"not found: {ln}")
    starts.append(words[wi][1]); wi += 1
subprocess.run(["ffmpeg","-loglevel","error","-y","-i",src,"-ar","22050","-ac","1",f"{out}/_full.wav"],check=True)
a, sr = sf.read(f"{out}/_full.wav")
cuts = [max(0, s - 0.12) for s in starts] + [len(a) / sr]
hop = int(sr * 0.01)
for k in range(len(lines)):
    seg = a[int(cuts[k]*sr):int(cuts[k+1]*sr)]
    e = np.array([np.sqrt(np.mean(seg[i:i+hop]**2)) for i in range(0, len(seg), hop)])
    loud = e > e.max() * 0.04
    keep = []; run = 0
    for i, l in enumerate(loud):
        run = 0 if l else run + 1
        if l or run <= 10: keep.append(i)
    idx = np.where(loud)[0]; keep = [i for i in keep if idx[0] - 2 <= i <= idx[-1] + 6]
    seg = np.concatenate([seg[i*hop:(i+1)*hop] for i in keep])
    sf.write(f"{out}/_c{k}.wav", seg, sr, subtype="PCM_16")
    subprocess.run(["ffmpeg","-loglevel","error","-y","-i",f"{out}/_c{k}.wav","-af",f"atempo={tempo}",f"{out}/l{k}.wav"],check=True)
# точные слова каждой фразы
res = {}
for k in range(len(lines)):
    r = subprocess.run(["ffmpeg","-loglevel","error","-i",f"{out}/l{k}.wav","-ar","16000","-ac","1","-f","f32le","-"],capture_output=True).stdout
    sg, _ = m.transcribe(np.frombuffer(r, np.float32), language="ru", word_timestamps=True)
    res[str(k)] = [[w.word.strip(), round(w.start, 3), round(w.end, 3)] for s in sg for w in s.words]
    print(k, round(len(sf.read(f"{out}/l{k}.wav")[0]) / sr, 2), " ".join(w[0] for w in res[str(k)]))
json.dump(res, open(f"{out}/words.json", "w"), ensure_ascii=False)
