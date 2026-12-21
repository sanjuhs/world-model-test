# Literature Review: 3D Gaussian Avatars, Interactive Human-Scene Worlds & World Models

This review maps every major research family related to building a **compact, audio- and action-driven personal 3D world model**, answers whether anyone has already trained this exact system, and evaluates what it takes to turn it into a **NeurIPS / CVPR / SIGGRAPH** paper.

---

## 1. Audio-Driven 3D Gaussian Splatting Talking-Head Avatars

These papers replace slow NeRFs with explicit 3D Gaussian Splatting (3DGS) to achieve real-time (60–130+ FPS) talking heads driven by speech.

| Project / Paper | Venue / Year | Core Representation | Key Innovation |
| :--- | :--- | :--- | :--- |
| **3D Gaussian Splatting** ([arXiv:2308.04079](https://arxiv.org/abs/2308.04079)) | SIGGRAPH 2023 | Anisotropic 3D Gaussians + tile rasterizer | Foundational real-time explicit 3DGS radiance field rendering. |
| **GaussianAvatars** ([arXiv:2312.16281](https://arxiv.org/abs/2312.16281)) | CVPR 2024 | 3DGS rigged to FLAME mesh triangles | Anchored Gaussians directly onto FLAME mesh faces so expressions & head rotations deform splats naturally in 3D. |
| **FlashAvatar** ([arXiv:2312.02214](https://arxiv.org/abs/2312.02214)) | CVPR 2024 | 3DGS on UV surface + tiny offset MLP | Ultra-fast (>300 FPS on GPU) personal head avatar trained from a short monocular video using a lightweight deformation MLP. |
| **TalkingGaussian** ([arXiv:2404.15264](https://arxiv.org/abs/2404.15264)) | ECCV 2024 | Dual-branch Deformable 3DGS | Decouples **face** and **inside-mouth** branches to eliminate lip/teeth blur and achieve structure-persistent lip-sync. |
| **GaussianTalker** ([arXiv:2404.16012](https://arxiv.org/abs/2404.16012) / [arXiv:2404.14037](https://arxiv.org/abs/2404.14037)) | ACM MM 2024 | 3DGS + FLAME + Spatial-Audio Attention | Speaker-specific motion translator + learnable FLAME embeddings; real-time (~120–130 FPS) and pose-controllable. |
| **GaussianSpeech** | Late 2024 | 3DGS + Audio-Conditioned Transformer | Adds perceptual & wrinkle-aware losses to capture fine micro-expressions (furrows, creases) from speech. |
| **GaussianHeadTalk / GaussianFlameTalk** | WACV 2025/2026 | 3DGS + 3DMM/FLAME + Transformer | Specifically fixes temporal "wobbling" artifacts from noisy head trackers via transformer parameter smoothing. |
| **AudioLift** | 2026 | Multi-view Video → Full-Head 3DGS | Breaks free of rigid 3DMM/FLAME limits to support extreme expressions and full 360° heads from sparse input. |

**Takeaway:** High-fidelity, real-time audio-driven 3DGS *heads* are proven and mature — but they almost always stop at the neck/shoulders and ignore the surrounding 3D room.

---

## 2. Interactive Human Avatars Inside 3D Gaussian Scenes

These papers bridge the gap between an **animatable human** and a **persistent 3D room/environment**.

| Project / Paper | Venue / Year | Core Idea | Relevance to Your Project |
| :--- | :--- | :--- | :--- |
| **AHA!** (*Animating Human Avatars in Diverse Scenes with Gaussian Splatting*) | 2025 | Drops animatable 3DGS humans into scanned 3DGS rooms (ScanNet++ / SuperSplat) using opacity-based contact & navigation cues. | Directly mirrors your "static room splat + moving avatar" idea, including realistic floor/chair contact. |
| **AniGS / GEM** (*Gaussian Eigen Models*) | CVPR / NeurIPS 2025 | Lightweight animatable full-body 3DGS avatars from casual monocular smartphone videos running at 50+ FPS. | Shows full-body motion can stay compact and real-time without multi-camera studios. |
| **ExAvatar** ([arXiv:2407.21686](https://arxiv.org/abs/2407.21686)) | ECCV 2024 | Expressive full-body 3DGS avatar combining SMPL-X body + face/hands from monocular video. | Shows how to unify body pose (`SMPL-X`) and facial expressions in one Gaussian rig. |
| **EGGS** (*Exchangeable Gaussian Splatting*) | NeurIPS / CVPR | Hybrid 2D/3D Gaussians for cleaner multi-view geometry and game-engine exportability. | Helps keep room + avatar geometry clean under novel camera angles. |

**Takeaway:** Researchers have started placing 3DGS humans into 3DGS rooms, but these systems focus on **body navigation/pose**, not **joint audio-driven talking + room-level world dynamics**.

---

## 3. Playable Video & 3D Spatial World Models

These are the landmark "World Models" that predict future visual states given actions.

| Project / Paper | Organization / Venue | Architecture | Strengths & Limits |
| :--- | :--- | :--- | :--- |
| **World Models** ([arXiv:1803.10122](https://arxiv.org/abs/1803.10122)) | NeurIPS 2018 | Conv-VAE + MDN-RNN | Foundational blueprint: compress frames → predict latent dynamics → control. |
| **Genie** ([arXiv:2402.15391](https://arxiv.org/abs/2402.15391)) | Google DeepMind | Video Tokenizer + Latent Action Model + Dynamics Transformer | Learns playable interactive worlds from unlabeled video; massive scale, cloud-only. |
| **DIAMOND** ([arXiv:2405.12399](https://arxiv.org/abs/2405.12399)) | NeurIPS 2024 | Diffusion World Model (UNet/DiT) | Proved diffusion models can act as playable neural game engines (e.g., CS:GO / Atari). |
| **Oasis** | Decart / Etched | Autoregressive Video DiT | First real-time playable neural *Minecraft* — suffers from long-horizon drift/forgetting when you turn around. |
| **Marble & Atlas** ([worldlabs.ai](https://www.worldlabs.ai)) | World Labs (Fei-Fei Li) | Spatial-Temporal Foundation Model → **3D Gaussian Splats** | Moves beyond flat 2D drift by outputting persistent, explorable 3DGS worlds (`.PLY`/`.SPZ`) with camera control. |
| **PhysGM & Diff4Splat** | CVPR 2026 | Feed-Forward 4D Gaussian World Models | Predict dynamic 4D Gaussian physics directly instead of slow per-scene optimization. |

---

## 4. Has Anyone Actually Trained *This Exact* World Model Yet?

**Short answer: Every individual piece exists, but the unified personal system is still wide open.**

- **Talking-head 3DGS papers** (*TalkingGaussian, GaussianTalker, FlashAvatar*) do real-time speech-to-face, **not** walking/interacting in a 3D room.
- **Human-in-scene 3DGS papers** (*AHA!, ExAvatar*) put full-body avatars in rooms, **not** high-fidelity audio-driven conversational dynamics.
- **World models** (*DIAMOND, Oasis, Genie, Atlas*) simulate interactive environments, **not** a personalized, single-smartphone, ~50M-parameter talking+walking digital twin that runs at 60 FPS on a MacBook.

---

## 5. Could This Go to NeurIPS (or CVPR / SIGGRAPH)?

**Honest research answer:**
- **As an engineering mashup alone?** *No.* Combining off-the-shelf `Wav2Vec2` + `FLAME` + `TalkingGaussian` + a COLMAP room splat is a great portfolio project, not a NeurIPS paper.
- **With one sharp, measurable scientific contribution?** **Yes — 100% competitive for NeurIPS, CVPR, ICLR, or SIGGRAPH!**

### 4 Concrete NeurIPS-Caliber Research Angles You Could Build Here

1. **Unified Multi-Scale Causal World Dynamics (Speech + Room Navigation):**
   - *The gap:* High-frequency facial micro-motion (20ms phonemes, blinks) and low-frequency 3D room navigation (walking, sitting, turning, scene contact) are currently modeled by completely separate systems.
   - *The contribution:* A single unified causal world model that predicts joint `audio + spatial action → face + body + scene-contact` dynamics with **zero drift over 10+ minute rollouts**.

2. **Extreme Compression for On-Device Personal World Models:**
   - *The gap:* Video world models require 10B+ parameters and datacenter GPUs.
   - *The contribution:* A principled distillation & hybrid 3DGS architecture proving a **<20M-parameter, <50 MB** personal world model can run at **60 FPS on consumer laptops/phones** while beating 2D diffusion baselines on long-horizon identity, lip-sync, and 3D consistency.

3. **Markerless Latent-Action 3DGS Worlds (Genie-meets-3DGS):**
   - *The gap:* Current 3DGS avatars rely heavily on brittle off-the-shelf FLAME/SMPL-X trackers that fail on occlusions, side profiles, and extreme expressions.
   - *The contribution:* Unsupervised discovery of controllable **latent action tokens** directly driving 3DGS deformations from casual single-smartphone footage.

4. **NeurIPS Datasets & Benchmarks Track (Personal 4D World Benchmark):**
   - *The gap:* There is no standard benchmark evaluating **long-horizon (5–10 min) audio-driven human + 3D room world models** for drift, lip-sync, gaze, and physical contact simultaneously.
   - *The contribution:* Release a clean multi-hour single-room capture protocol, baseline hybrid model, and standardized evaluation suite.

### Venue Fit Cheat Sheet
- **NeurIPS:** Best for *dynamics modeling, latent action learning, long-horizon drift prevention, compression/scaling laws, or Datasets & Benchmarks*.
- **CVPR / ICCV / ECCV:** Best for *3DGS avatar reconstruction, monocular tracking, audio-to-motion fidelity, and human-scene interaction*.
- **SIGGRAPH / SIGGRAPH Asia:** Best for *real-time 60+ FPS rendering, visual photorealism, and interactive graphics pipelines*.
