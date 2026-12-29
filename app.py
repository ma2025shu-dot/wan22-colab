import subprocess, time, requests
API = "http://127.0.0.1:8188/api"
from huggingface_hub import hf_hub_download
import os, shutil
INTERP = {"なし(16fps)": None, "2倍・速い(32fps)": "rife_v4.26.safetensors", "2倍・FILM(32fps)": "film_net_fp16.safetensors"}
os.makedirs("/content/ComfyUI/models/frame_interpolation", exist_ok=True)
for n in filter(None, INTERP.values()):
    dst = "/content/ComfyUI/models/frame_interpolation/" + n
    if not os.path.exists(dst):
        shutil.move(hf_hub_download("Comfy-Org/frame_interpolation", "frame_interpolation/" + n, local_dir="/content/dl"), dst)

def alive():
    try: return requests.get(API + "/system_stats", timeout=2).ok
    except Exception: return False
if not alive():
    server = subprocess.Popen(["python", "main.py", "--port", "8188"], cwd="/content/ComfyUI",
                              stdout=open("/content/comfy.log", "w"), stderr=subprocess.STDOUT)
    for _ in range(180):
        if alive(): break
        if server.poll() is not None: break
        time.sleep(2)
print("起動OK" if alive() else open("/content/comfy.log").read()[-3000:])
if not alive():
    raise SystemExit(1)

import websocket, json, secrets, re, math, wave, gradio as gr, random, uuid, glob, subprocess, time, requests, os, shutil
from PIL import Image, ImageOps

def fit_size(img, area):
    w, h = img.size
    s = (area / (w * h)) ** 0.5
    return round(w * s / 16) * 16, round(h * s / 16) * 16

STORE = "/content/drive/MyDrive/wan22_i2v"

def save_input(img, w, h):
    name = uuid.uuid4().hex + ".png"
    ImageOps.fit(ImageOps.exif_transpose(img).convert("RGB"), (w, h), Image.LANCZOS).save("/content/ComfyUI/input/" + name)
    return name

def node(cls, **inputs):
    return {"class_type": cls, "inputs": inputs}

def build(start, end, prompt, negative, w, h, length, seed, prefix, fast, interp):
    g = {
      "clip": node("CLIPLoader", clip_name="umt5_xxl_fp8_e4m3fn_scaled.safetensors", type="wan"),
      "vae": node("VAELoader", vae_name="wan_2.1_vae.safetensors"),
      "pos": node("CLIPTextEncode", text=prompt, clip=["clip", 0]),
      "neg": node("CLIPTextEncode", text=negative, clip=["clip", 0]),
      "img1": node("LoadImage", image=start),
    }
    for k in ("high", "low"):
        g["unet_"+k] = node("UNETLoader", unet_name=f"wan2.2_i2v_{k}_noise_14B_fp8_scaled.safetensors", weight_dtype="default")
        g["lora_"+k] = node("LoraLoaderModelOnly", model=["unet_"+k, 0], strength_model=1.0,
                            lora_name=f"wan2.2_i2v_lightx2v_4steps_lora_v1_{k}_noise.safetensors")
        if not fast:
            del g["lora_"+k]
        g["shift_"+k] = node("ModelSamplingSD3", model=[("lora_" if fast else "unet_")+k, 0],
                             shift=5.0 if fast else 8.0)
    cond = dict(positive=["pos", 0], negative=["neg", 0], vae=["vae", 0],
                width=w, height=h, length=length, batch_size=1, start_image=["img1", 0])
    if end:
        g["img2"] = node("LoadImage", image=end)
        g["cond"] = node("WanFirstLastFrameToVideo", end_image=["img2", 0], **cond)
    else:
        g["cond"] = node("WanImageToVideo", **cond)
    steps, cfg = (4, 1.0) if fast else (20, 3.5)
    half = steps // 2
    base = dict(steps=steps, cfg=cfg, sampler_name="euler", scheduler="simple",
                positive=["cond", 0], negative=["cond", 1])
    g["s1"] = node("KSamplerAdvanced", model=["shift_high", 0], latent_image=["cond", 2], add_noise="enable",
                   noise_seed=seed, start_at_step=0, end_at_step=half, return_with_leftover_noise="enable", **base)
    g["s2"] = node("KSamplerAdvanced", model=["shift_low", 0], latent_image=["s1", 0], add_noise="disable",
                   noise_seed=seed, start_at_step=half, end_at_step=steps, return_with_leftover_noise="disable", **base)
    g["dec"] = node("VAEDecode", samples=["s2", 0], vae=["vae", 0])
    images = ["dec", 0]
    if interp:
        g["im"] = node("FrameInterpolationModelLoader", model_name=interp)
        g["fi"] = node("FrameInterpolate", interp_model=["im", 0], images=images, multiplier=2)
        images = ["fi", 0]
    g["save"] = node("SaveImage", images=images, filename_prefix=prefix + "/f")
    return g

_tr = None
def to_english(text):
    """日本語が含まれていれば英語に訳す（英語はそのまま）"""
    global _tr
    text = (text or "").strip()
    if not re.search(r"[ぁ-んァ-ヶ一-龠]", text):
        return text
    if _tr is None:
        from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
        _tr = (AutoTokenizer.from_pretrained("staka/fugumt-ja-en"),
               AutoModelForSeq2SeqLM.from_pretrained("staka/fugumt-ja-en"))
    tok, model = _tr
    parts = [p for p in re.split(r"[。\n]+", text) if p.strip()]
    ids = model.generate(**tok(parts, return_tensors="pt", padding=True), max_new_tokens=120)
    return ", ".join(t.rstrip(". ") for t in tok.batch_decode(ids, skip_special_tokens=True))

def build_talk(image, audio, prompt, negative, w, h, length, seed, prefix, fast, interp):
    g = {
      "clip": node("CLIPLoader", clip_name="umt5_xxl_fp8_e4m3fn_scaled.safetensors", type="wan"),
      "vae": node("VAELoader", vae_name="wan_2.1_vae.safetensors"),
      "pos": node("CLIPTextEncode", text=prompt, clip=["clip", 0]),
      "neg": node("CLIPTextEncode", text=negative, clip=["clip", 0]),
      "img": node("LoadImage", image=image),
      "aud": node("LoadAudio", audio=audio),
      "enc": node("AudioEncoderLoader", audio_encoder_name="wav2vec2_large_english_fp16.safetensors"),
      "feat": node("AudioEncoderEncode", audio_encoder=["enc", 0], audio=["aud", 0]),
      "unet": node("UNETLoader", unet_name="wan2.2_s2v_14B_fp8_scaled.safetensors", weight_dtype="default"),
    }
    model = ["unet", 0]
    if fast:
        g["lora"] = node("LoraLoaderModelOnly", model=model, strength_model=1.0,
                         lora_name="wan2.2_t2v_lightx2v_4steps_lora_v1.1_high_noise.safetensors")
        model = ["lora", 0]
    g["shift"] = node("ModelSamplingSD3", model=model, shift=8.0)
    g["cond"] = node("WanSoundImageToVideo", positive=["pos", 0], negative=["neg", 0], vae=["vae", 0],
                     width=w, height=h, length=length, batch_size=1,
                     ref_image=["img", 0], audio_encoder_output=["feat", 0])
    g["s"] = node("KSampler", model=["shift", 0], positive=["cond", 0], negative=["cond", 1], latent_image=["cond", 2],
                  seed=seed, steps=4 if fast else 20, cfg=1.0 if fast else 6.0,
                  sampler_name="uni_pc", scheduler="simple", denoise=1.0)
    # 公式ワークフローと同じく、最初のコマの乱れを防ぐために先頭を重ねてから切り落とす
    g["first"] = node("LatentCut", samples=["s", 0], dim="t", index=0, amount=1)
    g["cat"] = node("LatentConcat", samples1=["first", 0], samples2=["s", 0], dim="t")
    g["dec"] = node("VAEDecode", samples=["cat", 0], vae=["vae", 0])
    g["trim"] = node("ImageFromBatch", image=["dec", 0], batch_index=3, length=4096)
    images = ["trim", 0]
    if interp:
        g["im"] = node("FrameInterpolationModelLoader", model_name=interp)
        g["fi"] = node("FrameInterpolate", interp_model=["im", 0], images=images, multiplier=2)
        images = ["fi", 0]
    g["save"] = node("SaveImage", images=images, filename_prefix=prefix + "/f")
    return g

def error_text(entry):
    for kind, data in entry["status"].get("messages", []):
        if kind == "execution_error":
            msg = data.get("exception_message", "")
            if "out of memory" in msg.lower():
                return "VRAM不足です。画質を下げるか4秒にしてください"
            return msg[:800]
    return "/content/comfy.log を確認してください"

def run_graph(g, progress):
    cid = uuid.uuid4().hex
    try:
        ws = websocket.create_connection(f"ws://127.0.0.1:8188/ws?clientId={cid}", timeout=3)
    except Exception:
        ws = None
    try:
        r = requests.post(API + "/prompt", json={"prompt": g, "client_id": cid}, timeout=30)
        if not r.ok:
            raise gr.Error(r.text[:1500])
        pid = r.json()["prompt_id"]
        total = sum(n["inputs"]["steps"] // (2 if n["class_type"] == "KSamplerAdvanced" else 1)
                    for n in g.values() if n["class_type"].startswith("KSampler"))
        steps, stage = {}, "準備中（モデル読み込み）"
        began = time.time()
        fails = 0
        while True:
            try:
                hist = requests.get(f"{API}/history/{pid}", timeout=60).json()
                fails = 0
            except requests.RequestException:
                hist = {}
                fails += 1
                if fails >= 10:
                    raise gr.Error("ComfyUIから応答がありません。/content/comfy.log を確認してください")
            if pid in hist:
                break
            if time.time() - began > 3600:
                requests.post(API + "/interrupt", timeout=10)
                raise gr.Error("1時間を超えたため中止しました")
            until = time.time() + 3
            while ws and time.time() < until:
                try:
                    msg = ws.recv()
                    if not isinstance(msg, str):
                        continue
                    msg = json.loads(msg)
                    d = msg.get("data", {})
                    if msg.get("type") == "progress" and str(d.get("node", "")).startswith("s"):
                        steps[d["node"]] = d["value"]
                        stage = "生成中"
                except websocket.WebSocketTimeoutException:
                    pass
                except Exception:
                    ws = None
            done = sum(steps.values())
            if done >= total:
                stage = "仕上げ中（映像化・保存）"
            frac = min(done / total, 1.0) * 0.9
            progress(frac, desc=f"{stage} {done}/{total}ステップ・{int(time.time() - began) // 60}分経過")
            if not ws:
                time.sleep(3)
        if hist[pid]["status"]["status_str"] != "success":
            raise gr.Error(error_text(hist[pid]))
    finally:
        if ws:
            ws.close()

def encode(frames, fps, seed, audio=None, duration=None):
    os.makedirs("/content/videos", exist_ok=True)
    name = time.strftime("%Y%m%d_%H%M%S", time.gmtime(time.time() + 9*3600)) + f"_seed{seed}"
    out = f"/content/videos/{name}.mp4"
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-pattern_type", "glob", "-i", frames + "/*.png"]
    if audio:
        cmd += ["-i", audio, "-map", "0:v", "-map", "1:a", "-c:a", "aac", "-t", f"{duration:.3f}"]
    subprocess.run(cmd + ["-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", out], check=True)
    return out, name

def store(out, name, info):
    try:
        os.makedirs(STORE + "/videos", exist_ok=True)
        shutil.copy(out, f"{STORE}/videos/{name}.mp4")
        with open(f"{STORE}/videos/{name}.json", "w") as f:
            json.dump(info, f, ensure_ascii=False, indent=1)
        commit = subprocess.check_output(["git", "-C", "/content/ComfyUI", "rev-parse", "HEAD"], text=True)
        with open(STORE + "/comfy_commit.txt", "w") as f:
            f.write(commit)
        status = f"ドライブに保存しました: wan22_i2v/videos/{name}.mp4"
    except OSError as e:
        status = f"ドライブへの保存に失敗しました。下の動画をダウンロードしてください（{e}）"
    return status + f"\n使った指示文: {info['prompt']}"

def talk(img, audio, prompt, negative, mode, quality, seed, smooth, progress=gr.Progress()):
    if img is None or audio is None:
        raise gr.Error("画像と音声の両方を入れてください")
    area = {"速い(480p相当)": 832*480, "標準(640x640相当)": 640*640, "高画質(720p相当・重い)": 1280*720}[quality]
    img = ImageOps.exif_transpose(img)
    w, h = fit_size(img, area)
    seed = int(seed) if seed is not None and seed >= 0 else random.randrange(2**32)
    job = uuid.uuid4().hex
    wav_name = job + ".wav"
    wav = "/content/ComfyUI/input/" + wav_name
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", audio, "-t", "5", "-ac", "1", "-ar", "44100", wav], check=True)
    with wave.open(wav) as f:
        duration = f.getnframes() / f.getframerate()
    length = math.ceil(max(round(duration * 16) - 1, 16) / 4) * 4 + 1
    duration = max(duration, 1.0)
    image = save_input(img, w, h)
    frames = f"/content/ComfyUI/output/{job}"
    english = to_english(prompt)
    try:
        run_graph(build_talk(image, wav_name, english, to_english(negative), w, h, length, seed, job,
                             mode.startswith("高速"), INTERP[smooth]), progress)
        out, name = encode(frames, 32 if INTERP[smooth] else 16, seed, wav, duration)
    finally:
        shutil.rmtree(frames, ignore_errors=True)
        for p in ("/content/ComfyUI/input/" + image, wav):
            if os.path.exists(p):
                os.remove(p)
    info = dict(type="lipsync", prompt=english, japanese=prompt, mode=mode, quality=quality,
                size=f"{w}x{h}", seed=seed, smooth=smooth)
    return out, store(out, name, info)

def generate(img1, img2, prompt, negative, mode, seconds, quality, seed, smooth, progress=gr.Progress()):
    if img1 is None:
        raise gr.Error("開始画像を入れてください")
    area = {"速い(480p相当)": 832*480, "標準(640x640相当)": 640*640, "高画質(720p相当・重い)": 1280*720}[quality]
    img1 = ImageOps.exif_transpose(img1)
    w, h = fit_size(img1, area)
    seed = int(seed) if seed is not None and seed >= 0 else random.randrange(2**32)
    job = uuid.uuid4().hex
    start = save_input(img1, w, h)
    end = save_input(img2, w, h) if img2 is not None else None
    frames = f"/content/ComfyUI/output/{job}"
    japanese = prompt
    prompt, negative = to_english(prompt), to_english(negative)
    try:
        g = build(start, end, prompt, negative, w, h, int(seconds) * 16 + 1, seed, job, mode.startswith("高速"), INTERP[smooth])
        fps = 32 if INTERP[smooth] else 16
        run_graph(g, progress)
        out, name = encode(frames, fps, seed)
    finally:
        shutil.rmtree(frames, ignore_errors=True)
        for n in (start, end):
            if n:
                os.remove("/content/ComfyUI/input/" + n)
    info = dict(prompt=prompt, negative=negative, mode=mode, seconds=seconds, quality=quality,
                size=f"{w}x{h}", seed=seed, end_image=end is not None, smooth=smooth, japanese=japanese)
    return out, store(out, name, info)

QUALITY = ["速い(480p相当)", "標準(640x640相当)", "高画質(720p相当・重い)"]
MODES = ["高速(4ステップ)", "高品質(20ステップ・時間がかかる)"]
NEG = "low quality, blurry, distorted hands, extra fingers, static"

with gr.Blocks(title="画像から動画") as demo:
    with gr.Row():
        with gr.Column():
            with gr.Tab("動かす"):
                with gr.Row():
                    a = gr.Image(label="開始画像（必須）", type="pil", height=240)
                    b = gr.Image(label="終了画像（任意）", type="pil", height=240)
                p = gr.Textbox(label="動きの指示（日本語OK）", value="キャラクターがゆっくり微笑んでまばたきする。髪が風で揺れる")
                sec = gr.Radio([4, 5], value=5, label="秒数")
                btn = gr.Button("生成", variant="primary")
            with gr.Tab("喋らせる"):
                with gr.Row():
                    ti = gr.Image(label="キャラ画像", type="pil", height=240)
                    au = gr.Audio(label="音声（先頭5秒まで使用）", type="filepath")
                tp = gr.Textbox(label="様子の指示（日本語OK）", value="女の子がカメラを見て話している")
                tbtn = gr.Button("喋らせる", variant="primary")
            with gr.Accordion("詳細設定（両方のタブに共通）", open=True):
                en = gr.Textbox(label="英訳の確認", interactive=False)
                tr = gr.Button("指示文の英訳を確認（動かすタブ）")
                ng = gr.Textbox(label="避けたい要素（高品質モードのみ有効・日本語OK）", value=NEG)
                mode = gr.Radio(MODES, value=MODES[0], label="モード")
                q = gr.Radio(QUALITY, value=QUALITY[0], label="画質")
                sd = gr.Number(value=-1, label="シード（-1でランダム）", precision=0)
                smooth = gr.Radio(list(INTERP), value="2倍・速い(32fps)", label="なめらかさ")
        with gr.Column():
            v = gr.Video(label="完成した動画", height=480)
            st = gr.Textbox(label="保存状況", interactive=False)
    tr.click(to_english, p, en)
    btn.click(generate, [a, b, p, ng, mode, sec, q, sd, smooth], [v, st], concurrency_id="gpu")
    tbtn.click(talk, [ti, au, tp, ng, mode, q, sd, smooth], [v, st], concurrency_id="gpu")

password = secrets.token_urlsafe(9)
print(f"ログイン ユーザー名: shu  パスワード: {password}", flush=True)
demo.queue().launch(share=True, debug=True, auth=("shu", password), allowed_paths=["/content/videos"])
