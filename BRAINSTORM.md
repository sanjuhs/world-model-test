# World Model Test — Brainstorm & Architecture Guide

## 1. How World Models Work

An LLM predicts the next **text token** given previous tokens. A **World Model** does the same thing for an environment: it predicts the **next visual state** given the **past states** and an **action (control signal)**.

$$z_{t+1} = f(z_{\le t},\; a_t)$$

Almost every modern video world model has **three core pieces**:

1. **Tokenizer / VAE (Vision Compressor)**
   - Compresses raw video frames (e.g. `256×256×3`) into compact latent vectors or discrete tokens ($z_t$).
   - Without this, predicting raw pixels directly is way too expensive.
2. **Dynamics Model (The "World" Brain)**
   - Usually a **Transformer** (autoregressive next-token prediction, like an LLM) or a **Diffusion / Flow-Matching Transformer (DiT)** (denoising the next latent frame).
   - Takes past latents $z_{t-k \dots t}$ + action $a_t$ and predicts $z_{t+1}$.
3. **Decoder (Renderer)**
   - Turns the predicted latent $z_{t+1}$ back into a visible video frame.

```
[Past Frames] ──► Encoder (VAE) ──► Latents z_t ──┐
                                                  ├──► Dynamics Model (Transformer / DiT) ──► Next Latent z_{t+1} ──► Decoder ──► Next Frame
[Action / Audio a_t] ─────────────────────────────┘
```

---

## 2. Is 4–5 Hours of Your Talking Video Enough?

**Yes — 4 to 5 hours is plenty** for a single-person, fixed-camera domain (~430k–540k frames at 30 fps).

How far it goes depends on the approach:

| Approach | Data Needed | Compute Needed | Visual Quality | Learning Value |
| :--- | :--- | :--- | :--- | :--- |
| **From-scratch Toy Model (64×64 or 128×128)** | 1–5 hours | Mac (MPS) or 1× consumer GPU | Blurry / lo-fi, but real lip & head motion | Highest — you build every piece |
| **Pretrained VAE + Custom Dynamics Model** | 2–5 hours | 1× GPU (e.g. RTX 3090/4090 or Colab A100) | Sharp face, coherent motion | High — skips pixel-compression headache |
| **Fine-tuning / LoRA on a Talking-Head Base** | 5–30 mins | 1× GPU | Photorealistic | Lower — mostly data prep & config |

### What is the "Action" ($a_t$) in a Talking-Head World Model?
A pure video model just hallucinates continuation. To make it a **world model**, you give it a control signal at each step:
- **Audio embeddings** (e.g., HuBERT / Wav2Vec2 / Whisper encoder features per frame) so your speech drives lip sync, head nods, and expressions.
- **Optional steering controls**: gaze direction, head pose (yaw/pitch/roll), or emotion tags.

---

## 3. Toy Project Options

### Option A: "Me-World" — Audio-Driven Talking-Head World Model (Recommended for your 4–5 hr dataset)
- **Step 1 (Data Prep):** Crop & align your face from the 4–5 hr video at 15–25 fps; extract aligned audio features per frame (e.g. Wav2Vec2).
- **Step 2 (Encode):** Compress every frame into latents using a lightweight pretrained VAE (or train a small Conv-VAE at `64×64` from scratch).
- **Step 3 (Dynamics):** Train a small causal Transformer or Flow-Matching model:
  - Input: last $N$ frame latents + current audio window
  - Output: next frame latent
- **Step 4 (Rollout):** Feed new audio (your voice or TTS) and watch the model autoregressively generate you talking.

### Option B: Classic Micro World Model (From Scratch in <300 Lines of PyTorch)
- Based on Ha & Schmidhuber (*World Models*, 2018) or mini-DIAMOND.
- Works on either a simple 2D game (e.g., CarRacing / Pong) **or** `64×64` crops of your talking video.
- Train a tiny VAE + GRU/Transformer dynamics model end-to-end on your local machine to see latent rollouts and "dreaming" firsthand.

### Option C: Interactive Avatar via Pretrained Pipeline
- If the priority is **quality** over building from scratch, fine-tune an open-source audio-driven portrait model (e.g., LivePortrait / Hallo / EchoMimic) on 15–30 minutes of your cleanest footage.

---

## 4. Key Practical Challenges to Plan For

1. **Autoregressive Drift:** When a model feeds its own predicted frames back in, small errors compound over time. Fixes: *diffusion forcing*, *noise augmentation* during training (add slight noise to past frames so the model learns to self-correct).
2. **Audio-Visual Alignment:** Exact millisecond sync between video frames and audio chunks matters for crisp lip-sync.
3. **Compute & Hardware:** Knowing whether we're training locally on Apple Silicon (MPS) or a cloud NVIDIA GPU determines resolution (`64×64` vs `256×256`) and model size.

---

## 5. Deep Dive: One Room, One Shirt, One Session + Full-Body Movement

### Why "One Room, One Shirt, One Go" Is Actually a Superpower
For a **micro-world model**, visual consistency is a massive advantage:
- **Zero wasted capacity:** Fixed camera, constant lighting, same background, and same shirt mean the model doesn't spend parameters learning outfits, rooms, or lighting changes. 100% of its capacity goes into **your face, lips, expressions, and body dynamics**.
- **The trade-off:** The model will only know *that* room and *that* shirt — which is exactly what makes a micro-world tractable on a single NVIDIA GPU.

### Talking Head vs. Walking Around (The Big Trade-Off)
Combining **high-fidelity talking** and **walking around the room** in one model introduces two real challenges:

1. **Pixel Budget (Face Resolution):**
   - If the camera is zoomed out enough to show your full body walking, your face is only ~40–60 pixels tall — too small for crisp lip-sync and micro-expressions unless you train at high resolution (`512×512`–`720p`).
   - **Practical solution:** Build in two phases (or two camera setups):
     - **Phase 1 (Talking Head / Upper Body):** Chest-up framing → high-fidelity lips, eyes, head movement, and hand gestures.
     - **Phase 2 (Room Micro-World):** Wide framing → walking, sitting, turning, and moving through the room.

2. **Action Signals ($a_t$) — What Controls Movement?**
   - For **talking**, audio embeddings (`Wav2Vec2` / `HuBERT`) directly explain mouth, jaw, and rhythmic head motion.
   - For **walking around**, audio doesn't tell the model whether to walk left, turn around, or sit down. You need an **explicit control signal** per frame, automatically extracted from your video during preprocessing:
     - **2D/3D Pose / Keypoints** (via `DWPose` / `MediaPipe`) or a compact **control vector**: `(x, y, scale, facing_angle, head_yaw, head_pitch, speaking_audio)`.
     - At inference, you can drive the model with WASD keys (walk/turn) + your microphone (talk)!

### Honest Fidelity Expectations on an NVIDIA GPU
- **Pretrained VAE + From-Scratch Dynamics Model (Pure Option A):**
  - Best for deeply understanding world-model mechanics.
  - With 4–5 hrs of single-room footage on an NVIDIA GPU (e.g., RTX 4090 / A100), you can get smooth head motion, recognizable identity, and working lip-sync at `256×256`, though fine details (teeth, fingers, fast turns) will be slightly soft.
- **Fine-Tuning a Pretrained Video Backbone (e.g., Wan / LTX-Video / CogVideoX / EchoMimic) with your custom conditioning:**
  - The base model already understands human anatomy, physics, and faces.
  - Fine-tuning it on your consistent 1-room dataset yields **dramatically higher fidelity** (near-photorealistic) with far less compute.

### Recording Checklist (If Shooting in One Go Today)
If you record today, a few small habits will 10× your dataset quality:
1. **Lock your camera settings:** Tripod, manual focus, manual exposure, manual white balance (no auto-brightness pumping).
2. **Use artificial indoor lighting** rather than window light — sunlight shifts over 4–5 hours and breaks the "static world" assumption.
3. **Record 10 seconds of the empty room** at the start (super useful as a clean background reference).
4. **Audio:** Close mic (lavalier or desk mic) with minimal room echo.
5. **Cover the full state space:**
   - *For talking head:* Speak naturally across varied topics/emotions, include silent listening/blinking/nodding, look left/right/up/down, and use natural hand gestures.
   - *For walking around:* Walk across every part of the floor you want the model to know, turn full 360°, sit down and stand up, and stand at multiple distances from the camera.
6. **Start with a 30–60 min pilot:** You don't *have* to record 5 hours blindly before testing — recording 30–60 minutes cleanly first lets us verify preprocessing, latent quality, and training dynamics before you invest in the full 4–5 hour shoot.

---

## 6. Research Deep Dive: World Labs (Atlas / Marble), 3D Gaussian Splats & Hybrid Architecture

### What World Labs' Atlas & Marble Actually Do
- **Marble** (product) and **Atlas** (foundation spatial-temporal model) by Fei-Fei Li's **World Labs** move away from hallucinating flat 2D video frames (which suffer from drift and forget what's behind the camera).
- Instead, Atlas processes 2D images + 3D depth maps and outputs a **persistent 3D representation using 3D Gaussian Splats (`.PLY` / `.SPZ`)**, combined with neural rendering and camera-controlled generation.
- **Why this is huge for your project:** Splitting your micro-world into **explicit 3D geometry (Gaussian Splats)** + a **neural dynamics network** gives you far sharper fidelity, zero identity drift, real-time rendering (30–100+ FPS), and free camera movement — at a fraction of the GPU cost of pure 2D video diffusion.

### The Hybrid "3DGS + Neural Dynamics" Architecture for Your Micro-World
Instead of forcing one giant 2D neural network to memorize your face, body, AND room pixels from scratch:
1. **Static Room = 3D Gaussian Splat:** Walk around your empty room for 1–2 minutes with your camera → reconstruct the room as a persistent 3DGS scene.
2. **You = Animatable 3D Gaussian Avatar:** Bind 3D Gaussians to a parametric 3D face/body rig (**FLAME** for face/head, **SMPL-X** for full body), plus a small neural deformation network for non-rigid details (wrinkles, shirt folds, hair, mouth interior).
   - *Reference papers/repos:* `TalkingGaussian`, `FlashAvatar`, `GaussianAvatars`, `ExAvatar`.
3. **Neural Dynamics Model (The "Brain"):** Predicts your **motion parameters** over time (lip/jaw/expression blendshapes, head rotation, blinks, hand gestures, walking trajectory) rather than raw pixels.

```
[Script (Optional)] ──► Voice-Cloned TTS ──► [Audio]
                                               │
                                               ▼
                                 Frozen Speech Encoder (Wav2Vec2 / HuBERT)
                                               │
                                               ▼
                         Neural Dynamics Model (Audio + Pose History ──► Next Motion / FLAME + SMPL-X)
                                               │
                                               ▼
                         Animatable 3D Gaussian Avatar + Static Room 3DGS ──► Real-Time Video Frame
```

### Audio-Driven vs. Script-Driven (and English Fine-Tuning)
- **Audio-driven is the core primitive:** Feed live or recorded audio → predicts next motion/frame.
- **Script-driven is just 1 modular layer on top:** `Text Script` → **Voice-Cloned TTS** (cloned from your own footage, e.g. F5-TTS / XTTS) → `Audio` → `World Model`. You can even add an LLM "director" to turn stage directions (`[walks to desk]`, `[nods]`) into pose/path targets.
- **Do you need to fine-tune the audio model on English?** **No.** Pretrained speech encoders (`Wav2Vec2`, `HuBERT`, `Whisper`) already understand English phonemes and prosody out of the box. You keep the audio encoder **frozen** and only train the lightweight **Audio → Motion** mapping on your speaking style.

---

## 7. GPU Hours & Compute Budget (1× RTX 4090 or A100)

| Approach | Data Needed | Est. GPU Hours | Approx. Cloud Cost | Fidelity & Speed |
| :--- | :--- | :--- | :--- | :--- |
| **Hybrid 3DGS Avatar + Audio-to-Motion** *(Atlas-inspired)* | 5–15 min (avatar) + 1–4 hrs (motion style) | **5–15 GPU hrs** (~20m room, 1–3h avatar, 4–12h motion) | **$5 – $30** | Crisp 3D identity, **real-time (30–100 FPS)**, free camera |
| **Fine-Tune Pretrained Video DiT (LoRA)** | 15–60 min curated clips | **6–24 GPU hrs** | **$10 – $50** | High photorealism, slow inference (seconds/frame) |
| **Pure 2D Latent World Model (Option A from scratch)** | 4–5 hours | **40–150 GPU hrs** | **$60 – $250** | Best for learning 2D latent dynamics; softer details |

---

## 8. Camera Choice: iPhone Air vs. DJI Osmo Action 4

**Recommendation: Use the iPhone Air** on a tripod (not the DJI Action 4).
- **Lens Distortion:** The DJI Action 4 has an ultra-wide action lens that warps facial geometry up close (hurting 3D face tracking and Gaussian Splat alignment). Its linear/dewarp mode crops and softens detail.
- **Indoor Quality:** The iPhone's main sensor + processing gives much cleaner skin detail, dynamic range, and lower noise under indoor lighting.
- **Resolution:** iPhone records **4K** (higher than 2.7K), which downsamples cleanly to `1080p` or `512×512`.
- **Key Settings on iPhone:** Tripod + 1x (or 2x for chest-up) + **AE/AF Lock** (or Blackmagic Camera app to lock shutter/ISO/WB) + **SDR (turn off HDR/Dolby Vision)** at 30 fps.

---

## 9. Next Steps

Decide which architecture we want to blueprint and prototype first:
1. **Atlas-inspired Hybrid (3DGS Room + Animatable 3DGS Avatar + Audio-to-Motion)** — fastest to train, highest 3D consistency, real-time, cheapest GPU budget.
2. **Pure 2D Neural Video World Model (VAE + Diffusion/Autoregressive Dynamics)** — closer to Genie/Sora-style end-to-end latent video prediction.
