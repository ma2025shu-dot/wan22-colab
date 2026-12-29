import os, re, json, time, shutil, secrets, subprocess, tempfile
import gradio as gr, soundfile as sf, torch
from qwen_tts import Qwen3TTSModel

STORE = "/content/drive/MyDrive/wan22_i2v"
VOICES, AUDIOS = STORE + "/voices", STORE + "/audios"
os.makedirs(VOICES, exist_ok=True)
os.makedirs(AUDIOS, exist_ok=True)

model = Qwen3TTSModel.from_pretrained("Qwen/Qwen3-TTS-12Hz-1.7B-Base", device_map="cuda:0",
                                      dtype=torch.bfloat16, attn_implementation="sdpa")

def voices():
    return sorted(f[:-4] for f in os.listdir(VOICES) if f.endswith(".wav"))

def register(name, audio, text, agree):
    name = re.sub(r'[\\/:*?"<>|]', "", (name or "").strip())
    if not agree:
        raise gr.Error("自分の声か、許可を得た声であることを確認してください")
    if not (name and audio and (text or "").strip()):
        raise gr.Error("名前、録音、話した文章の3つを入れてください")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", audio, "-t", "30", "-ac", "1", "-ar", "24000",
                    f"{VOICES}/{name}.wav"], check=True)
    with open(f"{VOICES}/{name}.txt", "w") as f:
        f.write(text.strip())
    return gr.update(choices=voices(), value=name), f"「{name}」を登録しました"

def sample(name):
    return f"{VOICES}/{name}.wav" if name else None

def speak(name, text, simple):
    if not name:
        raise gr.Error("先に声を登録するか、選んでください")
    if not (text or "").strip():
        raise gr.Error("読み上げる文章を入れてください")
    with open(f"{VOICES}/{name}.txt") as f:
        ref_text = f.read()
    wavs, sr = model.generate_voice_clone(text=text.strip(), language="Japanese",
                                          ref_audio=f"{VOICES}/{name}.wav",
                                          ref_text=None if simple else ref_text, x_vector_only_mode=simple)
    file = time.strftime("%Y%m%d_%H%M%S", time.gmtime(time.time() + 9*3600)) + ".wav"
    out = os.path.join(tempfile.gettempdir(), file)
    sf.write(out, wavs[0], sr)
    shutil.copy(out, f"{AUDIOS}/{file}")
    seconds = len(wavs[0]) / sr
    note = "（リップシンクは先頭5秒までです）" if seconds > 5 else ""
    return out, f"ドライブに保存: wan22_i2v/audios/{file}　長さ {seconds:.1f}秒{note}"

with gr.Blocks(title="声の読み上げ") as demo:
    with gr.Tab("読み上げる"):
        who = gr.Dropdown(choices=voices(), value=(voices() or [None])[0], label="使う声")
        check = gr.Audio(label="登録されている声（再生して確認）", type="filepath", interactive=False,
                         value=sample((voices() or [None])[0]))
        simple = gr.Checkbox(label="声質だけをまねる（録音の文章を使わない）")
        script = gr.Textbox(label="読み上げる文章", lines=4)
        go = gr.Button("音声を作る", variant="primary")
        result = gr.Audio(label="できた音声", type="filepath")
        info = gr.Textbox(label="保存状況", interactive=False)
    with gr.Tab("声を登録する"):
        name = gr.Textbox(label="声の名前（例：自分の声）")
        ref = gr.Audio(label="10〜30秒の録音（雑音のないもの）", type="filepath")
        ref_text = gr.Textbox(label="録音で話した文章（そのまま正確に）", lines=4)
        agree = gr.Checkbox(label="自分の声、または本人の許可を得た声です")
        add = gr.Button("登録する")
        msg = gr.Textbox(label="結果", interactive=False)
    add.click(register, [name, ref, ref_text, agree], [who, msg])
    who.change(sample, who, check)
    go.click(speak, [who, script, simple], [result, info])

password = secrets.token_urlsafe(9)
print(f"ログイン ユーザー名: shu  パスワード: {password}", flush=True)
demo.queue().launch(share=True, debug=True, auth=("shu", password), allowed_paths=[VOICES])
