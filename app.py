import streamlit as st
import asyncio, io, os, tempfile, requests
import edge_tts
import numpy as np
from PIL import Image
from moviepy.editor import (VideoClip, AudioFileClip,
                            concatenate_videoclips)

st.set_page_config(page_title="AI Cartoon Maker")
st.title("🎬 AI Cartoon Maker")

HF_TOKEN = st.secrets.get("HF_TOKEN", os.getenv("HF_TOKEN", ""))
MODEL = "black-forest-labs/FLUX.1-schnell"
API = f"https://api-inference.huggingface.co/models/{MODEL}"

VOICES = {
    "Madhur (पुरुष, हिंदी)": "hi-IN-MadhurNeural",
    "Swara (महिला, हिंदी)": "hi-IN-SwaraNeural",
    "Guy (Male, English)": "en-US-GuyNeural",
    "Jenny (Female, English)": "en-US-JennyNeural",
}

style = st.text_input("Art style",
                      "cute 3D cartoon, Pixar style, colorful")

st.subheader("Characters")
n_char = st.number_input("कितने characters?", 1, 4, 2)
chars = {}
for i in range(int(n_char)):
    c1, c2 = st.columns(2)
    name = c1.text_input(f"Character {i+1} नाम", key=f"n{i}")
    voice = c2.selectbox("Voice", list(VOICES), key=f"v{i}")
    if name:
        chars[name] = VOICES[voice]

st.subheader("Scenes (हर scene में एक dialogue)")
n_scene = st.number_input("कितने scenes?", 1, 12, 5)
scenes = []
for i in range(int(n_scene)):
    st.markdown(f"**Scene {i+1}**")
    who = st.selectbox("कौन बोलेगा", list(chars) or ["-"], key=f"w{i}")
    line = st.text_area("Dialogue", key=f"l{i}")
    desc = st.text_input("Scene में क्या दिखे (English में बेहतर)",
                         key=f"d{i}")
    scenes.append((who, line, desc))


def make_image(prompt):
    r = requests.post(
        API,
        headers={"Authorization": f"Bearer {HF_TOKEN}"},
        json={"inputs": f"{prompt}, {style}"},
        timeout=120,
    )
    r.raise_for_status()
    return Image.open(io.BytesIO(r.content)).convert("RGB")


async def make_voice(text, voice, path):
    await edge_tts.Communicate(text, voice).save(path)


def zoom_clip(img, duration, size=(768, 768)):
    img = img.resize((int(size[0] * 1.2), int(size[1] * 1.2)))
    w, h = img.size
    arr = np.array(img)

    def frame(t):
        s = 1 + 0.15 * (t / duration)
        cw, ch = int(size[0] * s), int(size[1] * s)
        x, y = (w - cw) // 2, (h - ch) // 2
        crop = Image.fromarray(arr[y:y + ch, x:x + cw])
        return np.array(crop.resize(size))

    return VideoClip(frame, duration=duration)


if st.button("🎥 Video बनाओ"):
    if not HF_TOKEN:
        st.error("HF_TOKEN secret नहीं मिला")
        st.stop()
    tmp = tempfile.mkdtemp()
    clips = []
    bar = st.progress(0.0)
    for i, (who, line, desc) in enumerate(scenes):
        if not line.strip():
            continue
        st.write(f"Scene {i+1} बन रहा है...")
        img = make_image(f"{who}, {desc}")
        apath = os.path.join(tmp, f"a{i}.mp3")
        asyncio.run(make_voice(line, chars[who], apath))
        audio = AudioFileClip(apath)
        dur = max(audio.duration + 0.5, 4)
        clip = zoom_clip(img, dur).set_audio(audio)
        clips.append(clip)
        bar.progress((i + 1) / len(scenes))
    if clips:
        final = concatenate_videoclips(clips, method="compose")
        out = os.path.join(tmp, "cartoon.mp4")
        final.write_videofile(out, fps=24, codec="libx264",
                              audio_codec="aac", logger=None)
        st.success(f"तैयार! Length: {final.duration:.0f} सेकंड")
        st.video(out)
        with open(out, "rb") as f:
            st.download_button("Download", f, "cartoon.mp4")
