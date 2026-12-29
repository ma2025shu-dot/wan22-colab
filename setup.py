import subprocess, sys, os

def run(*cmd):
    subprocess.run(cmd, check=True)

PIN = "/content/drive/MyDrive/wan22_i2v/comfy_commit.txt"  # 生成に成功した版。消すと最新版になる
if not os.path.isdir("/content/ComfyUI"):
    run("git", "clone", "--depth", "1", "https://github.com/comfyanonymous/ComfyUI", "/content/ComfyUI")
    if os.path.exists(PIN):
        commit = open(PIN).read().strip()
        run("git", "-C", "/content/ComfyUI", "fetch", "--depth", "1", "origin", commit)
        run("git", "-C", "/content/ComfyUI", "checkout", "-q", commit)
run(sys.executable, "-m", "pip", "install", "-q", "-r", "/content/ComfyUI/requirements.txt")
run(sys.executable, "-m", "pip", "install", "-q", "gradio", "huggingface_hub", "websocket-client", "deep-translator")

import os, shutil
from huggingface_hub import hf_hub_download
STORE = "/content/drive/MyDrive/wan22_i2v"
if not os.path.isdir("/content/drive/MyDrive"):
    raise SystemExit("Googleドライブがマウントされていません")
REPO = "Comfy-Org/Wan_2.2_ComfyUI_Repackaged"
FILES = {
  "diffusion_models": ["wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors",
                       "wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors",
                       "wan2.2_s2v_14B_fp8_scaled.safetensors"],
  "loras": ["wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors",
            "wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors",
            "wan2.2_t2v_lightx2v_4steps_lora_v1.1_high_noise.safetensors"],
  "audio_encoders": ["wav2vec2_large_english_fp16.safetensors"],
  "text_encoders": ["umt5_xxl_fp8_e4m3fn_scaled.safetensors"],
  "vae": ["wan_2.1_vae.safetensors"],
}
for folder, names in FILES.items():
    for n in names:
        dst = f"/content/ComfyUI/models/{folder}/{n}"
        if not os.path.exists(dst):
            saved = f"{STORE}/models/{folder}/{n}"
            if os.path.exists(saved):
                shutil.copy(saved, dst + ".part")
                os.replace(dst + ".part", dst)
            else:
                src = hf_hub_download(REPO, f"split_files/{folder}/{n}", local_dir="/content/dl")
                shutil.move(src, dst)
                try:
                    os.makedirs(os.path.dirname(saved), exist_ok=True)
                    shutil.copy(dst, saved + ".part")
                    os.replace(saved + ".part", saved)
                except OSError as e:
                    print("警告: ドライブに保存できませんでした（空き容量を確認）", e)
                    if os.path.exists(saved + ".part"):
                        os.remove(saved + ".part")
        print("OK", n)
