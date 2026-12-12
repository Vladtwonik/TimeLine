import sys, time, torch, soundfile as sf
from qwen_tts import Qwen3TTSModel
torch.set_num_threads(4)
out = sys.argv[1]
m = Qwen3TTSModel.from_pretrained("Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign", device_map="cpu", dtype=torch.float32)
instr = ("Adult male voice, around 30 years old, cheerful and energetic host of a fun YouTube quiz show for kids and teens. "
         "Warm, friendly, smiling voice, lively fast pace, playful and enthusiastic intonation with exciting emphasis, "
         "like a funny TV game show presenter. Medium pitch, clear diction.")
texts = {
 "v1": ("Только три процента пройдут этот тест! ... Первый уровень. Найди лишнюю букву! ... "
        "Сложный уровень. Найди число шестьдесят девять! ... Невозможный уровень! Какую цифру ты видишь? ... Пиши ответ в комментариях!"),
 "v2": ("Задержи дыхание и узнай, сколько лет твоим лёгким! ... Вдохни поглубже и не дыши! ... "
        "Двести шестьдесят восемь лет! ... Семьдесят восемь лет! ... Тридцать семь лет! ... "
        "Четырнадцать лет! Ещё чуть-чуть! ... Один год! Ты легенда! ... Пиши в комментариях, до какого уровня дошёл!"),
}
for k, txt in texts.items():
    torch.manual_seed(3)
    t = time.time()
    wavs, sr = m.generate_voice_design(text=txt, instruct=instr, language="Russian")
    sf.write(f"{out}/{k}.wav", wavs[0], sr); print("ok", k, len(wavs[0]) / sr, "s, took", round(time.time() - t), flush=True)
