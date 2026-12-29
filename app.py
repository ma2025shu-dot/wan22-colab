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

import json, secrets, gradio as gr, random, uuid, glob, subprocess, time, requests, os, shutil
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

def error_text(entry):
    for kind, data in entry["status"].get("messages", []):
        if kind == "execution_error":
            msg = data.get("exception_message", "")
            if "out of memory" in msg.lower():
                return "VRAM不足です。画質を下げるか4秒にしてください"
            return msg[:800]
    return "/content/comfy.log を確認してください"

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
    try:
        g = build(start, end, prompt, negative, w, h, int(seconds) * 16 + 1, seed, job, mode.startswith("高速"), INTERP[smooth])
        fps = 32 if INTERP[smooth] else 16
        r = requests.post(API + "/prompt", json={"prompt": g}, timeout=30)
        if not r.ok:
            raise gr.Error(r.text[:1500])
        pid = r.json()["prompt_id"]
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
            progress(0, desc=f"生成中 {int(time.time() - began)}秒経過")
            time.sleep(3)
        if hist[pid]["status"]["status_str"] != "success":
            raise gr.Error(error_text(hist[pid]))
        os.makedirs("/content/videos", exist_ok=True)
        name = time.strftime("%Y%m%d_%H%M%S", time.gmtime(time.time() + 9*3600)) + f"_seed{seed}"
        out = f"/content/videos/{name}.mp4"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-pattern_type", "glob", "-i", frames + "/*.png",
                        "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", out], check=True)
    finally:
        shutil.rmtree(frames, ignore_errors=True)
        for n in (start, end):
            if n:
                os.remove("/content/ComfyUI/input/" + n)
    info = dict(prompt=prompt, negative=negative, mode=mode, seconds=seconds, quality=quality,
                size=f"{w}x{h}", seed=seed, end_image=end is not None, smooth=smooth)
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
    return out, status

with gr.Blocks(title="画像から動画") as demo:
    with gr.Row():
        with gr.Column():
            with gr.Row():
                a = gr.Image(label="開始画像（必須）", type="pil", height=240)
                b = gr.Image(label="終了画像（任意）", type="pil", height=240)
            p = gr.Textbox(label="動きの指示（英語推奨）", value="the character slowly smiles and blinks, hair swaying in the wind, camera slowly zooms in")
            ng = gr.Textbox(label="避けたい要素（高品質モードのみ有効）", value="low quality, blurry, distorted hands, extra fingers, static")
            mode = gr.Radio(["高速(4ステップ)", "高品質(20ステップ・時間がかかる)"], value="高速(4ステップ)", label="モード")
            sec = gr.Radio([4, 5], value=5, label="秒数")
            q = gr.Radio(["速い(480p相当)", "標準(640x640相当)", "高画質(720p相当・重い)"], value="速い(480p相当)", label="画質")
            sd = gr.Number(value=-1, label="シード（-1でランダム）", precision=0)
            smooth = gr.Radio(list(INTERP), value="2倍・速い(32fps)", label="なめらかさ")
            btn = gr.Button("生成", variant="primary")
        with gr.Column():
            v = gr.Video(label="完成した動画", height=480)
            st = gr.Textbox(label="保存状況", interactive=False)
    btn.click(generate, [a, b, p, ng, mode, sec, q, sd, smooth], [v, st])

password = secrets.token_urlsafe(9)
print(f"ログイン ユーザー名: shu  パスワード: {password}", flush=True)
demo.queue().launch(share=True, debug=True, auth=("shu", password), allowed_paths=["/content/videos"])
