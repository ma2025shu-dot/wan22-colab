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

import threading, websocket, json, secrets, re, math, wave, gradio as gr, random, uuid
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

LORA_DIR = STORE + "/loras"
NONE = "なし"

def lora_files():
    """ドライブの loras フォルダにある .safetensors を一覧にする"""
    try:
        os.makedirs(LORA_DIR, exist_ok=True)
        link = "/content/ComfyUI/models/loras/user"
        if not os.path.exists(link):
            os.symlink(LORA_DIR, link)
        found = [os.path.relpath(os.path.join(r, f), LORA_DIR)
                 for r, _, fs in os.walk(LORA_DIR) for f in fs if f.endswith(".safetensors")]
    except OSError as e:
        print("LoRAフォルダを読めません:", e)
        found = []
    return [NONE] + sorted(found)

def refresh_loras():
    files = lora_files()
    return gr.update(choices=files, value=NONE), gr.update(choices=files, value=NONE)

def build(start, end, prompt, negative, w, h, length, seed, prefix, fast, interp,
          motion=False, lora=None, tune=None):
    tune = tune or {}
    shift = float(tune.get("shift", 5.0 if fast else 8.0))
    steps = int(tune.get("steps", 6 if motion else (4 if fast else 20)))
    cfg = float(tune.get("cfg", 1.0 if fast else 3.5))
    if not fast:
        steps = max(20, steps)
    raw = int(tune.get("raw_steps", 2))
    if motion:
        steps = max(steps, raw + 2)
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
                             shift=shift)
    cond = dict(positive=["pos", 0], negative=["neg", 0], vae=["vae", 0],
                width=w, height=h, length=length, batch_size=1, start_image=["img1", 0])
    if end:
        g["img2"] = node("LoadImage", image=end)
        g["cond"] = node("WanFirstLastFrameToVideo", end_image=["img2", 0], **cond)
    else:
        g["cond"] = node("WanImageToVideo", **cond)
    half = steps // 2
    base = dict(steps=steps, cfg=cfg, sampler_name="euler", scheduler="simple",
                positive=["cond", 0], negative=["cond", 1])
    g["s1"] = node("KSamplerAdvanced", model=["shift_high", 0], latent_image=["cond", 2], add_noise="enable",
                   noise_seed=seed, start_at_step=0, end_at_step=half, return_with_leftover_noise="enable", **base)
    g["s2"] = node("KSamplerAdvanced", model=["shift_low", 0], latent_image=["s1", 0], add_noise="disable",
                   noise_seed=seed, start_at_step=half, end_at_step=steps, return_with_leftover_noise="disable", **base)
    if motion:
        # 既存の3段階構成を維持し、区間長のみ有効な範囲に合わせる。
        mid = raw + max(1, (steps - raw) // 2)
        common = dict(sampler_name="euler", scheduler="simple", steps=steps,
                      positive=["cond", 0], negative=["cond", 1], noise_seed=seed)
        g["shift_raw"] = node("ModelSamplingSD3", model=["unet_high", 0], shift=shift)
        g["s0"] = node("KSamplerAdvanced", model=["shift_raw", 0], latent_image=["cond", 2], add_noise="enable",
                       cfg=3.5, start_at_step=0, end_at_step=raw, return_with_leftover_noise="enable", **common)
        g["s1"] = node("KSamplerAdvanced", model=["shift_high", 0], latent_image=["s0", 0], add_noise="disable",
                       cfg=1.0, start_at_step=raw, end_at_step=mid, return_with_leftover_noise="enable", **common)
        g["s2"] = node("KSamplerAdvanced", model=["shift_low", 0], latent_image=["s1", 0], add_noise="disable",
                       cfg=1.0, start_at_step=mid, end_at_step=steps, return_with_leftover_noise="disable", **common)
    g["dec"] = node("VAEDecode", samples=["s2", 0], vae=["vae", 0])
    images = ["dec", 0]
    if interp:
        g["im"] = node("FrameInterpolationModelLoader", model_name=interp)
        g["fi"] = node("FrameInterpolate", interp_model=["im", 0], images=images, multiplier=2)
        images = ["fi", 0]
    g["save"] = node("SaveImage", images=images, filename_prefix=prefix + "/f")
    if lora:
        high, low, strength = lora
        for key, name in (("shift_raw", high), ("shift_high", high), ("shift_low", low)):
            if key in g and name != NONE:
                g["user_" + key] = node("LoraLoaderModelOnly", model=g[key]["inputs"]["model"],
                                        lora_name="user/" + name, strength_model=strength)
                g[key]["inputs"]["model"] = ["user_" + key, 0]
    return g

GLOSSARY = STORE + "/glossary.txt"  # 1行に「日本語=English」。なくてもよい

def apply_glossary(text):
    """登録した用語だけを先に英語へ置き換える（文は分割しない）"""
    try:
        with open(GLOSSARY, encoding="utf-8-sig") as f:
            pairs = [line.strip().replace("＝", "=").split("=", 1) for line in f if not line.lstrip().startswith("#")]
    except (OSError, UnicodeDecodeError):
        return text
    pairs = [(j.strip(), e.strip()) for j, e in (x for x in pairs if len(x) == 2) if j.strip() and e.strip()]
    for j, e in sorted(pairs, key=lambda x: -len(x[0])):  # 長い用語を優先
        text = text.replace(j, f" {e} ")
    return text.strip()

def to_english(text):
    """日本語が含まれていれば全文をまとめて英語に訳す。失敗したら原文のまま使う"""
    text = apply_glossary((text or "").strip())
    if not re.search(r"[ぁ-んァ-ヶ一-龠]", text):
        return text
    try:
        r = requests.get("https://translate.googleapis.com/translate_a/single",
                         params={"client": "gtx", "sl": "ja", "tl": "en", "dt": "t", "q": text}, timeout=15)
        r.raise_for_status()
        return "".join(x[0] for x in r.json()[0] if x[0]).strip() or text
    except Exception as e:
        print("翻訳に失敗。日本語のまま使います:", type(e).__name__)
        gr.Warning(f"翻訳できなかったので日本語のまま使います（{type(e).__name__}）")
        return text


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
        if kind == "execution_interrupted":
            return "生成を中止しました"
        if kind == "execution_error":
            msg = data.get("exception_message", "")
            if "out of memory" in msg.lower():
                return "VRAM不足です。画質を下げるか4秒にしてください"
            return msg[:800]
    return "/content/comfy.log を確認してください"

CANCEL = threading.Event()  # 中止ボタンが押されたかどうか

def check_cancel():
    if CANCEL.is_set():
        raise gr.Error("生成を中止しました")

def request_stop(pid):
    """待ち行列から消し、実行中なら止める。どちらも受け付けられたら True"""
    try:
        requests.post(API + "/queue", json={"delete": [pid]}, timeout=10).raise_for_status()
        requests.post(API + "/interrupt", json={"prompt_id": pid}, timeout=10).raise_for_status()
        return True
    except requests.RequestException as e:
        print("中止の指示に失敗:", e)
        return False

def still_queued(pid):
    try:
        q = requests.get(API + "/queue", timeout=10).json()
        return any(item[1] == pid for item in q["queue_running"] + q["queue_pending"])
    except (requests.RequestException, ValueError, KeyError):
        return True  # 確認できない間は待つ

def run_graph(g, progress):
    cid = uuid.uuid4().hex
    try:
        ws = websocket.create_connection(f"ws://127.0.0.1:8188/ws?clientId={cid}", timeout=3)
    except Exception:
        ws = None
    try:
        check_cancel()  # 翻訳などの準備中に押された場合は送らない
        r = requests.post(API + "/prompt", json={"prompt": g, "client_id": cid}, timeout=30)
        if not r.ok:
            raise gr.Error(r.text[:1500])
        pid = r.json()["prompt_id"]
        total = sum(n["inputs"].get("end_at_step", n["inputs"]["steps"]) - n["inputs"].get("start_at_step", 0)
                    for n in g.values() if n["class_type"].startswith("KSampler"))
        steps, stage = {}, "準備中（モデル読み込み）"
        began = time.time()
        fails = 0
        stopping = False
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
            if CANCEL.is_set():
                if not stopping:
                    stopping = request_stop(pid)
                    if not stopping:
                        gr.Warning("中止できませんでした。もう一度試します")
                elif not still_queued(pid):
                    # 止まったことを確認してから終了する
                    check_cancel()
            if time.time() - began > 7200:
                requests.post(API + "/interrupt", timeout=10)
                raise gr.Error("2時間を超えたため中止しました")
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

def day_folder():
    """日本時間の日付フォルダ（例: videos/2026-12-30）を作って返す"""
    day = "videos/" + time.strftime("%Y-%m-%d", time.gmtime(time.time() + 9*3600))
    os.makedirs(f"{STORE}/{day}", exist_ok=True)
    return day

def store(out, name, info):
    try:
        day = day_folder()
        shutil.copy(out, f"{STORE}/{day}/{name}.mp4")
        with open(f"{STORE}/{day}/{name}.json", "w") as f:
            json.dump(info, f, ensure_ascii=False, indent=1)
        rev = subprocess.run(["git", "-C", "/content/ComfyUI", "rev-parse", "HEAD"], capture_output=True, text=True)
        if rev.returncode == 0:  # 版の記録に失敗しても、動画の表示は止めない
            with open(STORE + "/comfy_commit.txt", "w") as f:
                f.write(rev.stdout)
        status = f"ドライブに保存しました: wan22_i2v/{day}/{name}.mp4"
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
    probe = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", audio],
                           capture_output=True, text=True).stdout.strip()
    try:
        total = float(probe)
    except ValueError:  # 長さ情報を持たない録音形式もある
        total = 0
    if total > 5.1:
        gr.Warning(f"音声は{total:.1f}秒ありますが、先頭の5秒だけ使います")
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
                             not mode.startswith("高品質"), INTERP[smooth]), progress)
        out, name = encode(frames, 32 if INTERP[smooth] else 16, seed, wav, duration)
    finally:
        shutil.rmtree(frames, ignore_errors=True)
        for p in ("/content/ComfyUI/input/" + image, wav):
            if os.path.exists(p):
                os.remove(p)
    info = dict(type="lipsync", prompt=english, japanese=prompt, mode=mode, quality=quality,
                size=f"{w}x{h}", seed=seed, smooth=smooth)
    return out, store(out, name, info)

def generate(img1, img2, prompt, negative, mode, seconds, quality, seed, smooth,
             lora_high=NONE, lora_low=NONE, strength=0.8, trigger="", progress=gr.Progress(),
             preset="手動", shift=None, steps=None, raw_steps=None):
    tune = validate_tune(mode, shift, steps, raw_steps)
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
    # 合言葉は翻訳せずにそのまま先頭に付ける
    if (trigger or "").strip():
        prompt = f"{trigger.strip()}, {prompt}"
    lora = None if lora_high == lora_low == NONE else (lora_high, lora_low, strength)
    if lora and NONE in (lora_high, lora_low):
        gr.Warning(f"LoRAは{'high' if lora_low == NONE else 'low'}側だけに使います。"
                   "high/lowの2ファイルがある場合は両方選んでください")
    try:
        g = build(start, end, prompt, negative, w, h, int(seconds) * 16 + 1, seed, job,
                  not mode.startswith("高品質"), INTERP[smooth],
                  motion=mode.startswith("動き重視"), lora=lora, tune=tune)
        fps = 32 if INTERP[smooth] else 16
        run_graph(g, progress)
        out, name = encode(frames, fps, seed)
    finally:
        shutil.rmtree(frames, ignore_errors=True)
        for n in (start, end):
            if n:
                os.remove("/content/ComfyUI/input/" + n)
    info = dict(prompt=prompt, negative=negative, mode=mode, seconds=seconds, quality=quality,
                size=f"{w}x{h}", seed=seed, end_image=end is not None, smooth=smooth, japanese=japanese,
                lora_high=lora_high, lora_low=lora_low, lora_strength=strength,
                preset=preset, shift=tune["shift"], steps=tune["steps"],
                raw_steps=tune["raw_steps"] if mode == MODES[1] else None)
    return out, store(out, name, info)

QUALITY = ["速い(480p相当)", "標準(640x640相当)", "高画質(720p相当・重い)"]
MODES = ["高速(4ステップ)", "動き重視(6ステップ・音声なし用)", "高品質(20ステップ・時間がかかる)"]
NEG = ("static, still, frozen, slideshow, slow motion, morphing, extra fingers, "
       "fused fingers, extra limbs, deformed hands, blurry, low quality")
# 既存の3モードを基準にした汎用プリセット。
# 数値は元コードの既定値を維持（画質改善の実測値ではない）。
PRESETS = {
    "手動": dict(mode=MODES[0], quality=QUALITY[0], seconds=5),
    "高速プレビュー": dict(mode=MODES[0], quality=QUALITY[0], seconds=4),
    "標準": dict(mode=MODES[0], quality=QUALITY[1], seconds=5),
    "動き重視": dict(mode=MODES[1], quality=QUALITY[0], seconds=5),
    "高品質": dict(mode=MODES[2], quality=QUALITY[1], seconds=5),
    "騎乗位": dict(mode=MODES[1], quality=QUALITY[0], seconds=5, shift=6.5, steps=10, raw_steps=3, lora=0.75,
                   prompt="騎乗位。腰を上下に振り、胸が揺れる。上半身は画面内に留まる。カメラ固定。"),
    "背面騎乗位": dict(mode=MODES[1], quality=QUALITY[0], seconds=5, shift=6.5, steps=10, raw_steps=3, lora=0.75,
                   prompt="背面騎乗位。腰を前後に動かす。背中と腰まで画面に入れる。カメラ固定。"),
    "正常位": dict(mode=MODES[1], quality=QUALITY[0], seconds=5, shift=6.0, steps=10, raw_steps=3, lora=0.7,
                   prompt="正常位。腰を前後に突き、肌が当たって揺れる。カメラ固定。"),
    "バック": dict(mode=MODES[1], quality=QUALITY[0], seconds=5, shift=6.0, steps=10, raw_steps=3, lora=0.7,
                   prompt="バック。後ろから激しく突かれる。髪と胸が揺れる。カメラ固定。"),
    "駅弁/フルネルソン": dict(mode=MODES[1], quality=QUALITY[0], seconds=5, shift=5.5, steps=8, raw_steps=2, lora=0.6,
                   prompt="抱え上げられた体位。空中で突かれる。全身を画面に入れる。カメラ固定。"),
    "フェラ": dict(mode=MODES[1], quality=QUALITY[1], seconds=4, shift=4.5, steps=8, raw_steps=2, lora=0.5,
                   prompt="フェラ。口を前後に動かし、頬をすぼめて上目遣い。カメラ固定。"),
    "イマラチオ": dict(mode=MODES[1], quality=QUALITY[1], seconds=4, shift=4.5, steps=8, raw_steps=2, lora=0.6,
                   prompt="イマラチオ。喉の奥まで咥え、鼻が股間に当たる。目が潤む。カメラ固定。"),
    "手コキ": dict(mode=MODES[1], quality=QUALITY[1], seconds=4, shift=4.0, steps=8, raw_steps=2, lora=0.4,
                   prompt="手コキ。手で上下にしごく。手とペニスの寄り。カメラ固定。"),
    "手マン": dict(mode=MODES[1], quality=QUALITY[1], seconds=4, shift=4.0, steps=8, raw_steps=2, lora=0.4,
                   prompt="手マン。指でかき回し、手首が速く動く。股間の寄り。カメラ固定。"),
}
MOTIONS = {
    "手を振る": "右手を顔の横で大きく2回振る。笑顔。",
    "振り向く": "ゆっくり後ろを振り向いて、こちらを見る。",
    "笑顔になる": "まばたきしてから、にっこり笑う。",
    "両手を上げる": "両手を大きく頭の上に上げる。",
    "歩いてくる": "こちらに向かって歩いてくる。",
    "風になびく": "髪と服が風で大きく揺れる。",
    "カメラが寄る": "カメラがゆっくり顔に近づく。",
    "カメラ固定": "カメラは固定。",
}

def mode_defaults(mode):
    if mode == MODES[2]:
        return 8.0, 20, 2
    if mode == MODES[1]:
        return 5.0, 6, 2
    return 5.0, 4, 2

def apply_preset(name):
    # 手動では設定値に触れない。
    if name == "手動":
        return tuple(gr.update() for _ in range(8))
    p = PRESETS.get(name)
    if p is None:
        raise gr.Error("不明なプリセットです")
    shift, steps, raw_steps = mode_defaults(p["mode"])
    return (gr.update(value=p["mode"]), gr.update(value=p["quality"]),
            gr.update(value=p["seconds"]),
            gr.update(value=p.get("shift", shift)),
            gr.update(value=p.get("steps", steps)),
            gr.update(value=p.get("raw_steps", raw_steps)),
            gr.update(value=p.get("lora", 0.8)),
            gr.update(value=p["prompt"]) if "prompt" in p else gr.update())

def apply_mode_defaults(mode):
    return tuple(gr.update(value=x) for x in mode_defaults(mode))

def add_motion(name, current):
    """選んだ動きを指示の後ろに足す（入力した文は消さない）"""
    text = MOTIONS.get(name, "")
    current = (current or "").strip()
    if not text or text in current:
        return current
    if current and current[-1] not in "。.!?！？":
        current += "。"
    return current + text

def cancel():
    CANCEL.set()
    gr.Info("中止を受け付けました。止まるまで少し時間がかかることがあります")

def last_seed(video):
    m = re.search(r"_seed(\d+)", os.path.basename(video or ""))
    if not m:
        raise gr.Error("先に動画を1本生成してください")
    return int(m.group(1))

def validate_tune(mode, shift=None, steps=None, raw_steps=None):
    if mode not in MODES:
        raise gr.Error("モードの指定が不正です")
    default_shift, default_steps, default_raw = mode_defaults(mode)
    try:
        shift = float(default_shift if shift is None else shift)
        steps = int(default_steps if steps is None else steps)
        raw_steps = int(default_raw if raw_steps is None else raw_steps)
    except (TypeError, ValueError, OverflowError):
        raise gr.Error("詳細設定は数値で入力してください")
    if not math.isfinite(shift) or not 1.0 <= shift <= 12.0:
        raise gr.Error("Shiftは1〜12の範囲にしてください")
    if not 2 <= steps <= 40 or not 1 <= raw_steps <= 10:
        raise gr.Error("ステップ数が範囲外です")
    if mode == MODES[2]:
        steps = max(20, steps)
    if mode == MODES[1]:
        steps = max(steps, raw_steps + 2)
    return dict(shift=shift, steps=steps, raw_steps=raw_steps,
                cfg=3.5 if mode == MODES[2] else 1.0)


def sampling_settings_changed(mode, shift=None, steps=None, raw_steps=None):
    """None と元の既定値は未変更。手動設定でも変更があれば検出する。"""
    defaults = mode_defaults(mode)
    for value, default in zip((shift, steps, raw_steps), defaults):
        if value is None:
            continue
        try:
            if not math.isclose(float(value), float(default), rel_tol=1e-9, abs_tol=1e-9):
                return True
        except (TypeError, ValueError, OverflowError):
            return True
    return False

def create(img, end, audio, prompt, negative, mode, seconds, quality, seed, smooth,
           lora_high, lora_low, strength, trigger,
           preset="手動", shift=None, steps=None, raw_steps=None, progress=gr.Progress()):
    """音声があれば喋る動画、なければ動く動画を作る。"""
    CANCEL.clear()
    if preset not in PRESETS:
        raise gr.Error("プリセットの指定が不正です")
    if audio:
        if sampling_settings_changed(mode, shift, steps, raw_steps):
            gr.Warning("音声付き動画では詳細サンプリング設定を使用せず、元の音声用設定で処理します")
        if end is not None:
            gr.Warning("音声がある時は終了画像を使いません")
        if mode.startswith("動き重視"):
            gr.Warning("動き重視モードは音声なし用です。今回は高速で作ります")
            mode = MODES[0]
        if lora_high != NONE or lora_low != NONE:
            gr.Warning("LoRAは音声なしの動画用です。今回は使いません")
        return talk(img, audio, prompt, negative, mode, quality, seed, smooth, progress)
    return generate(img, end, prompt, negative, mode, seconds, quality, seed, smooth,
                    lora_high, lora_low, strength, trigger, progress=progress,
                    preset=preset, shift=shift, steps=steps, raw_steps=raw_steps)

def mix(video, se, voice_vol, se_vol, se_start, bgm, bgm_vol):
    """生成済みの動画に効果音とBGMを重ねて音量を調整する（映像は作り直さない）"""
    if not video:
        raise gr.Error("先に動画を生成してください")
    def probe(*args):
        return subprocess.check_output(["ffprobe", "-v", "error", *args, "-of", "csv=p=0", video], text=True).strip()
    duration = float(probe("-show_entries", "format=duration"))
    has_voice = bool(probe("-select_streams", "a", "-show_entries", "stream=index"))
    if not has_voice and not se and not bgm:
        raise gr.Error("音がありません。効果音かBGMを入れてください")
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", video]
    filters, labels = [], []
    if has_voice:
        filters.append(f"[0:a]aresample=44100,volume={voice_vol}[v]")
        labels.append("[v]")
    if se:
        cmd += ["-i", se]
        filters.append(f"[1:a]aresample=44100,volume={se_vol},adelay={int(se_start * 1000)}:all=1[s]")
        labels.append("[s]")
    if bgm:
        index = 2 if se else 1
        cmd += ["-stream_loop", "-1", "-i", bgm]  # 短いBGMは繰り返し、最後は0.5秒かけて消す
        filters.append(f"[{index}:a]aresample=44100,volume={bgm_vol},atrim=0:{duration:.3f},"
                       f"afade=t=out:st={max(duration - 0.5, 0):.3f}:d=0.5[b]")
        labels.append("[b]")
    join = f"amix=inputs={len(labels)}:duration=longest:normalize=0," if len(labels) > 1 else ""
    filters.append("".join(labels) + join + "alimiter=limit=0.95:level=false,apad[a]")
    name = os.path.splitext(os.path.basename(video))[0] + "_mix" + time.strftime("%H%M%S")
    out = f"/content/videos/{name}.mp4"
    subprocess.run(cmd + ["-filter_complex", ";".join(filters), "-map", "0:v", "-map", "[a]", "-c:v", "copy",
                          "-c:a", "aac", "-t", f"{duration:.3f}", out], check=True)
    try:
        day = day_folder()
        shutil.copy(out, f"{STORE}/{day}/{name}.mp4")
        status = f"ドライブに保存しました: wan22_i2v/{day}/{name}.mp4"
    except OSError as e:
        status = f"ドライブへの保存に失敗しました。動画をダウンロードしてください（{e}）"
    return out, status

with gr.Blocks(title="画像から動画") as demo:
    with gr.Row():
        with gr.Column():
            with gr.Row():
                a = gr.Image(label="画像（必須）", type="pil", height=240)
                b = gr.Image(label="終了画像（任意・音声なしの時だけ）", type="pil", height=240)
            au = gr.Audio(label="音声（任意・入れると喋ります／先頭5秒まで）", type="filepath")
            with gr.Row():
                pr = gr.Dropdown(list(PRESETS), value="手動", label="プリセット")
                tpl = gr.Dropdown(list(MOTIONS), value=None, label="動きを追加")
            p = gr.Textbox(label="動きや様子の指示（日本語OK）", value="キャラクターがゆっくり微笑んでまばたきする。髪が風で揺れる")
            sec = gr.Radio([4, 5], value=5, label="秒数（音声ありの時は音声の長さになります）")
            tr = gr.Button("英語に翻訳（指示欄を書き換え・手直し可）")
            with gr.Row():
                btn = gr.Button("生成", variant="primary")
                stop = gr.Button("中止")
            with gr.Accordion("LoRA（動きの追加・音声なし用）", open=False):
                lh = gr.Dropdown(lora_files(), value=NONE, label="high用（1ファイル型は配布元の指定がなければ両方に同じもの）")
                ll = gr.Dropdown(lora_files(), value=NONE, label="low用（2ファイル型はLOWの方）")
                ls = gr.Slider(0, 1.5, value=0.8, step=0.05, label="効きの強さ")
                tw = gr.Textbox(label="合言葉（トリガーワード・英語のまま）")
                rl = gr.Button("一覧を更新")
            with gr.Accordion("詳細設定", open=True):
                ng = gr.Textbox(label="避けたい要素（動き重視・高品質で有効・日本語OK）", value=NEG)
                mode = gr.Radio(MODES, value=MODES[0], label="モード")
                q = gr.Radio(QUALITY, value=QUALITY[0], label="画質")
                sd = gr.Number(value=-1, label="シード（-1でランダム）", precision=0)
                reuse = gr.Button("前回のシードを使う")
                smooth = gr.Radio(list(INTERP), value="2倍・速い(32fps)", label="なめらかさ")
            with gr.Accordion("上級者向け（通常は触らなくてOK）", open=False):
                with gr.Row():
                    shift_ctl = gr.Slider(1, 12, value=5.0, step=0.5, label="Shift（音声なし）")
                    steps_ctl = gr.Slider(2, 40, value=4, step=1, label="ステップ数（音声なし）")
                    raw_ctl = gr.Slider(1, 10, value=2, step=1, label="初期区間（動き重視のみ）")
        with gr.Column():
            v = gr.Video(label="完成した動画", height=480)
            st = gr.Textbox(label="保存状況", interactive=False)
            raw = gr.State()
            with gr.Accordion("効果音・BGMと音量（生成の後で何度でも調整可）", open=False):
                se = gr.Audio(label="効果音のファイル（任意）", type="filepath")
                voice_vol = gr.Slider(0, 2, value=1, step=0.1, label="声の音量")
                se_vol = gr.Slider(0, 2, value=0.6, step=0.1, label="効果音の音量")
                se_start = gr.Slider(0, 5, value=0, step=0.1, label="効果音を鳴らし始める秒")
                bgm = gr.Audio(label="BGMのファイル（任意）", type="filepath")
                bgm_vol = gr.Slider(0, 1, value=0.3, step=0.05, label="BGMの音量")
                mbtn = gr.Button("音を合成")
    pr.change(apply_preset, pr, [mode, q, sec, shift_ctl, steps_ctl, raw_ctl, ls, p])
    tpl.input(add_motion, [tpl, p], p)
    stop.click(cancel, None, None, queue=False)
    reuse.click(last_seed, raw, sd)
    mode.input(apply_mode_defaults, mode, [shift_ctl, steps_ctl, raw_ctl])
    tr.click(to_english, p, p)
    rl.click(refresh_loras, None, [lh, ll])
    btn.click(create, [a, b, au, p, ng, mode, sec, q, sd, smooth, lh, ll, ls, tw,
                       pr, shift_ctl, steps_ctl, raw_ctl], [v, st], concurrency_id="gpu").success(lambda x: x, v, raw)
    mbtn.click(mix, [raw, se, voice_vol, se_vol, se_start, bgm, bgm_vol], [v, st])

password = secrets.token_urlsafe(9)
print(f"ログイン ユーザー名: shu  パスワード: {password}", flush=True)
demo.queue().launch(share=True, debug=True, auth=("shu", password), allowed_paths=["/content/videos"])
