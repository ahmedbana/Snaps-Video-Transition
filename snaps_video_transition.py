from __future__ import annotations

import math
import torch
import torchaudio
import os
from fractions import Fraction

from comfy_api.latest import io, Input, InputImpl, Types

# ──────────────────────────────────────────────────────────────────────────────
# Predefined transition list (order shown in the ComfyUI dropdown)
# ──────────────────────────────────────────────────────────────────────────────
TRANSITIONS = [
    "Crossfade",
    "Fade to Black",
    "Fade to White",
    "Wipe Left",
    "Wipe Right",
    "Wipe Up",
    "Wipe Down",
    "Slide Left",
    "Slide Right",
    "Zoom In",
    "Zoom Out",
    "Radial Wipe",
    "Clock Wipe",
    "Barn Door",
    "Diagonal Wipe",
    "Dissolve",
]


# ──────────────────────────────────────────────────────────────────────────────
# Helper: resize a single frame [H, W, C] to [tH, tW, C]
# ──────────────────────────────────────────────────────────────────────────────
def _resize(frame: torch.Tensor, h: int, w: int) -> torch.Tensor:
    """Bilinear resize of a single HWC frame to (h, w)."""
    # grid_sample expects NCHW
    x = frame.permute(2, 0, 1).unsqueeze(0).float()          # [1, C, H, W]
    x = torch.nn.functional.interpolate(x, size=(h, w), mode="bilinear", align_corners=False)
    return x.squeeze(0).permute(1, 2, 0)                      # [h, w, C]


# ──────────────────────────────────────────────────────────────────────────────
# Helper: build output tensor from per-frame blend
# ──────────────────────────────────────────────────────────────────────────────
def _blend_frames(
    src: torch.Tensor,           # [N, H, W, C]
    dst: torch.Tensor,           # [N, H, W, C]
    mask: torch.Tensor,          # [N, H, W] or [N, H, W, 1], values 0→1  (1 = full dst)
) -> torch.Tensor:
    if mask.ndim == 3:
        mask = mask.unsqueeze(-1)                               # [N, H, W, 1]
    return src * (1.0 - mask) + dst * mask


# ──────────────────────────────────────────────────────────────────────────────
# Individual transition builders
# Each receives:   src, dst  – [H, W, C] float tensors (same resolution)
#                  t          – [N] tensor of progress values  0 → 1
# Returns: [N, H, W, C] float tensor
# ──────────────────────────────────────────────────────────────────────────────

def transition_crossfade(src, dst, t):
    N, H, W, C = t.shape[0], src.shape[0], src.shape[1], src.shape[2]
    alpha = t.view(N, 1, 1, 1)
    src_b = src.unsqueeze(0).expand(N, -1, -1, -1)
    dst_b = dst.unsqueeze(0).expand(N, -1, -1, -1)
    return src_b * (1.0 - alpha) + dst_b * alpha


def transition_fade_to_color(src, dst, t, color: float):
    N, H, W, C = t.shape[0], src.shape[0], src.shape[1], src.shape[2]
    # first half: src → colour; second half: colour → dst
    half = t.clone()
    src_b = src.unsqueeze(0).expand(N, -1, -1, -1)
    dst_b = dst.unsqueeze(0).expand(N, -1, -1, -1)
    colour = torch.full_like(src_b, color)
    frames = []
    for i in range(N):
        ti = t[i].item()
        if ti < 0.5:
            a = ti * 2.0
            frames.append(src_b[i] * (1 - a) + colour[i] * a)
        else:
            a = (ti - 0.5) * 2.0
            frames.append(colour[i] * (1 - a) + dst_b[i] * a)
    return torch.stack(frames, dim=0)


def transition_wipe(src, dst, t, direction: str):
    N, H, W, C = t.shape[0], src.shape[0], src.shape[1], src.shape[2]
    src_b = src.unsqueeze(0).expand(N, -1, -1, -1)
    dst_b = dst.unsqueeze(0).expand(N, -1, -1, -1)

    if direction in ("left", "right"):
        positions = torch.linspace(0, 1, W, device=src.device)        # [W]
        positions = positions.view(1, 1, W)                            # [1, 1, W]
        th = t.view(N, 1, 1)
        if direction == "left":
            mask = (positions <= th).float().unsqueeze(-1).expand(N, H, W, C)
        else:
            mask = (positions >= (1.0 - th)).float().unsqueeze(-1).expand(N, H, W, C)
    else:  # up / down
        positions = torch.linspace(0, 1, H, device=src.device)        # [H]
        positions = positions.view(1, H, 1)                            # [1, H, 1]
        th = t.view(N, 1, 1)
        if direction == "up":
            mask = (positions <= th).float().unsqueeze(-1).expand(N, H, W, C)
        else:
            mask = (positions >= (1.0 - th)).float().unsqueeze(-1).expand(N, H, W, C)

    return src_b * (1.0 - mask) + dst_b * mask


def transition_slide(src, dst, t, direction: str):
    """dst slides in from the specified edge; src slides out the opposite edge."""
    N, H, W, C = t.shape[0], src.shape[0], src.shape[1], src.shape[2]
    frames = []
    for i in range(N):
        ti = t[i].item()
        offset = int(round(ti * W)) if direction in ("left", "right") else int(round(ti * H))

        canvas = torch.zeros(H, W, C, device=src.device, dtype=src.dtype)

        if direction == "left":
            # dst slides in from right
            src_end = max(0, W - offset)
            dst_start = max(0, W - offset)
            if src_end > 0:
                canvas[:, :src_end, :] = src[:, offset:W, :]
            if dst_start < W:
                canvas[:, dst_start:, :] = dst[:, :W - dst_start, :]
        elif direction == "right":
            # dst slides in from left
            src_start = offset
            dst_end = offset
            if src_start < W:
                canvas[:, dst_end:, :] = src[:, :W - offset, :]
            if dst_end > 0:
                canvas[:, :dst_end, :] = dst[:, W - offset:, :]
        frames.append(canvas)
    return torch.stack(frames, dim=0)


def transition_zoom_in(src, dst, t):
    """dst zooms in from centre, replacing src."""
    N, H, W, C = t.shape[0], src.shape[0], src.shape[1], src.shape[2]
    frames = []
    for i in range(N):
        ti = float(t[i])
        # scale dst from 0 → 1 (crop window shrinks)
        scale = max(ti, 1e-4)
        # Central crop of dst scaled to full frame
        ch = max(1, int(H * scale))
        cw = max(1, int(W * scale))
        cy = (H - ch) // 2
        cx = (W - cw) // 2
        crop = dst[cy:cy+ch, cx:cx+cw, :]
        zoomed = _resize(crop, H, W)
        alpha = ti
        blended = src * (1 - alpha) + zoomed * alpha
        frames.append(blended)
    return torch.stack(frames, dim=0)


def transition_zoom_out(src, dst, t):
    """src zooms out to centre, revealing dst."""
    N, H, W, C = t.shape[0], src.shape[0], src.shape[1], src.shape[2]
    frames = []
    for i in range(N):
        ti = float(t[i])
        scale = max(1.0 - ti, 1e-4)
        ch = max(1, int(H * scale))
        cw = max(1, int(W * scale))
        cy = (H - ch) // 2
        cx = (W - cw) // 2
        # resize src down then paste onto dst background
        small = _resize(src, ch, cw)
        canvas = dst.clone()
        canvas[cy:cy+ch, cx:cx+cw, :] = small
        frames.append(canvas)
    return torch.stack(frames, dim=0)


def transition_radial_wipe(src, dst, t):
    """Expanding circle iris wipe from centre."""
    N, H, W, C = t.shape[0], src.shape[0], src.shape[1], src.shape[2]
    device = src.device
    cy, cx = H / 2.0, W / 2.0
    max_r = math.sqrt(cy**2 + cx**2)

    ys = torch.arange(H, device=device).float().view(H, 1).expand(H, W)
    xs = torch.arange(W, device=device).float().view(1, W).expand(H, W)
    dist = torch.sqrt((ys - cy) ** 2 + (xs - cx) ** 2)   # [H, W]
    norm_dist = dist / max_r                               # [H, W]  0..1

    src_b = src.unsqueeze(0).expand(N, -1, -1, -1)
    dst_b = dst.unsqueeze(0).expand(N, -1, -1, -1)

    th = t.view(N, 1, 1)
    mask = (norm_dist.unsqueeze(0) <= th).float()          # [N, H, W]
    mask = mask.unsqueeze(-1)                              # [N, H, W, 1]
    return src_b * (1 - mask) + dst_b * mask


def transition_clock_wipe(src, dst, t):
    """Clockwise sweep from 12 o'clock (top centre)."""
    N, H, W, C = t.shape[0], src.shape[0], src.shape[1], src.shape[2]
    device = src.device
    cy, cx = H / 2.0, W / 2.0

    ys = torch.arange(H, device=device).float().view(H, 1).expand(H, W)
    xs = torch.arange(W, device=device).float().view(1, W).expand(H, W)
    # atan2 measured clockwise from top (−y axis)
    angle = torch.atan2(xs - cx, -(ys - cy))              # range −π..π
    angle = (angle + math.pi) / (2 * math.pi)             # normalise 0..1

    src_b = src.unsqueeze(0).expand(N, -1, -1, -1)
    dst_b = dst.unsqueeze(0).expand(N, -1, -1, -1)

    th = t.view(N, 1, 1)
    mask = (angle.unsqueeze(0) <= th).float().unsqueeze(-1)
    return src_b * (1 - mask) + dst_b * mask


def transition_barn_door(src, dst, t):
    """Two halves split open (left half slides left, right half slides right)."""
    N, H, W, C = t.shape[0], src.shape[0], src.shape[1], src.shape[2]
    frames = []
    for i in range(N):
        ti = float(t[i])
        offset = int(round(ti * W / 2))
        canvas = dst.clone()
        half = W // 2
        # left door slides left
        l_w = max(0, half - offset)
        if l_w > 0:
            canvas[:, :l_w, :] = src[:, offset:offset + l_w, :]
        # right door slides right
        r_start = half + offset
        r_w = max(0, W - r_start)
        if r_w > 0:
            canvas[:, r_start:, :] = src[:, W - r_w - offset: W - offset, :]
        frames.append(canvas)
    return torch.stack(frames, dim=0)


def transition_diagonal_wipe(src, dst, t):
    """45° diagonal wipe from top-left to bottom-right."""
    N, H, W, C = t.shape[0], src.shape[0], src.shape[1], src.shape[2]
    device = src.device

    ys = torch.arange(H, device=device).float().view(H, 1).expand(H, W)
    xs = torch.arange(W, device=device).float().view(1, W).expand(H, W)
    diag = (ys / H + xs / W) / 2.0                        # [H, W] 0..1

    src_b = src.unsqueeze(0).expand(N, -1, -1, -1)
    dst_b = dst.unsqueeze(0).expand(N, -1, -1, -1)

    th = t.view(N, 1, 1)
    mask = (diag.unsqueeze(0) <= th).float().unsqueeze(-1)
    return src_b * (1 - mask) + dst_b * mask


def transition_dissolve(src, dst, t):
    """Random pixel dithered dissolve."""
    N, H, W, C = t.shape[0], src.shape[0], src.shape[1], src.shape[2]
    device = src.device

    # Fixed random noise per pixel so the threshold front progresses smoothly
    torch.manual_seed(42)
    noise = torch.rand(H, W, device=device)                # [H, W]

    src_b = src.unsqueeze(0).expand(N, -1, -1, -1)
    dst_b = dst.unsqueeze(0).expand(N, -1, -1, -1)

    th = t.view(N, 1, 1)
    mask = (noise.unsqueeze(0) <= th).float().unsqueeze(-1)
    return src_b * (1 - mask) + dst_b * mask


# ──────────────────────────────────────────────────────────────────────────────
# Main node
# ──────────────────────────────────────────────────────────────────────────────

class SnapsVideoTransition(io.ComfyNode):
    """
    Snaps Video Transition
    ======================
    Takes two videos, grabs the last frame of video A and the first frame of
    video B, then renders a transition clip of the requested duration using
    one of the built-in transition styles.
    """

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="SnapsVideoTransition",
            display_name="Snaps Video Transition",
            category="Snaps/Video",
            description=(
                "Generates a transition clip between two videos using the last "
                "frame of video A and the first frame of video B."
            ),
            inputs=[
                io.Video.Input("video_a", tooltip="First video – last frame used as transition source."),
                io.Video.Input("video_b", tooltip="Second video – first frame used as transition destination."),
                io.Combo.Input(
                    "transition_type",
                    options=TRANSITIONS,
                    default=TRANSITIONS[0],
                    tooltip="The transition style to apply.",
                ),
                io.Float.Input(
                    "duration_seconds",
                    default=3.0,
                    min=0.1,
                    max=60.0,
                    step=0.1,
                    tooltip="Duration of the transition clip in seconds.",
                ),
            ],
            outputs=[
                io.Video.Output(display_name="video"),
            ],
        )

    @classmethod
    def execute(
        cls,
        video_a: Input.Video,
        video_b: Input.Video,
        transition_type: str,
        duration_seconds: float,
    ) -> io.NodeOutput:

        # ── decode both videos ──────────────────────────────────────────────
        comp_a = video_a.get_components()
        comp_b = video_b.get_components()

        frames_a: torch.Tensor = comp_a.images.float()   # [Na, H, W, C]
        frames_b: torch.Tensor = comp_b.images.float()   # [Nb, H, W, C]
        fps = float(comp_a.frame_rate)

        # ── extract src / dst frames for the transition ─────────────────────
        src = frames_a[-1]   # last frame of A  [H, W, C]
        dst = frames_b[0]    # first frame of B [H, W, C]

        # Ensure both videos share the same resolution (use A's resolution)
        H, W, C = src.shape
        if dst.shape[0] != H or dst.shape[1] != W:
            dst = _resize(dst, H, W)

        # Resize all of video B to match video A if needed
        if frames_b.shape[1] != H or frames_b.shape[2] != W:
            frames_b = torch.stack(
                [_resize(frames_b[i], H, W) for i in range(frames_b.shape[0])],
                dim=0,
            )

        # ── extract audio ───────────────────────────────────────────────────
        audio_a = comp_a.audio
        audio_b = comp_b.audio

        # ── build progress linspace ─────────────────────────────────────────
        num_frames = max(1, round(fps * duration_seconds))
        t = torch.linspace(0.0, 1.0, num_frames, device=src.device)

        print(
            f"[SnapsVideoTransition] transition='{transition_type}'  "
            f"clip_frames={num_frames}  fps={fps}  duration={duration_seconds}s  "
            f"total_frames={frames_a.shape[0] + num_frames + frames_b.shape[0]}"
        )

        # ── dispatch to transition function ─────────────────────────────────
        tt = transition_type
        if tt == "Crossfade":
            transition_frames = transition_crossfade(src, dst, t)
        elif tt == "Fade to Black":
            transition_frames = transition_fade_to_color(src, dst, t, color=0.0)
        elif tt == "Fade to White":
            transition_frames = transition_fade_to_color(src, dst, t, color=1.0)
        elif tt == "Wipe Left":
            transition_frames = transition_wipe(src, dst, t, "left")
        elif tt == "Wipe Right":
            transition_frames = transition_wipe(src, dst, t, "right")
        elif tt == "Wipe Up":
            transition_frames = transition_wipe(src, dst, t, "up")
        elif tt == "Wipe Down":
            transition_frames = transition_wipe(src, dst, t, "down")
        elif tt == "Slide Left":
            transition_frames = transition_slide(src, dst, t, "left")
        elif tt == "Slide Right":
            transition_frames = transition_slide(src, dst, t, "right")
        elif tt == "Zoom In":
            transition_frames = transition_zoom_in(src, dst, t)
        elif tt == "Zoom Out":
            transition_frames = transition_zoom_out(src, dst, t)
        elif tt == "Radial Wipe":
            transition_frames = transition_radial_wipe(src, dst, t)
        elif tt == "Clock Wipe":
            transition_frames = transition_clock_wipe(src, dst, t)
        elif tt == "Barn Door":
            transition_frames = transition_barn_door(src, dst, t)
        elif tt == "Diagonal Wipe":
            transition_frames = transition_diagonal_wipe(src, dst, t)
        elif tt == "Dissolve":
            transition_frames = transition_dissolve(src, dst, t)
        else:
            # Fallback: crossfade
            transition_frames = transition_crossfade(src, dst, t)

        transition_frames = transition_frames.clamp(0.0, 1.0)

        # ── concatenate: video_a + transition + video_b ─────────────────────
        all_frames = torch.cat([frames_a, transition_frames, frames_b], dim=0)

        # ── handle audio concatenation ──────────────────────────────────────
        final_audio = None
        sound_path = os.path.join(os.path.dirname(__file__), "Sound.MP3")
        has_sound_file = os.path.exists(sound_path)
        
        if audio_a is not None or audio_b is not None or has_sound_file:
            # Determine target sample rate and channels from A (or B if A lacks audio)
            target_sr = 44100
            if audio_a is not None:
                target_sr = audio_a["sample_rate"]
            elif audio_b is not None:
                target_sr = audio_b["sample_rate"]
            
            # Extract target shape from reference audio, or fallback to 2 channels
            target_ch = 2
            device = frames_a.device
            dtype = torch.float32
            
            if audio_a is not None:
                wf_ref = audio_a["waveform"].squeeze(0)
                target_ch = wf_ref.shape[0]
                device = wf_ref.device
                dtype = wf_ref.dtype
            elif audio_b is not None:
                wf_ref = audio_b["waveform"].squeeze(0)
                target_ch = wf_ref.shape[0]
                device = wf_ref.device
                dtype = wf_ref.dtype

            def norm_audio(a, target_frames: int) -> torch.Tensor:
                """Return waveform [C, L], matching target channels. Pads to visual duration if missing."""
                if a is None or a.get("waveform") is None:
                    # Video has no audio. Synthesize silence matching its exact visual duration
                    silence_len = int((target_frames / fps) * target_sr)
                    return torch.zeros(target_ch, silence_len, device=device, dtype=dtype)
                
                wf = a["waveform"].squeeze(0)  # [C, L]
                
                # Match channels if needed
                if wf.shape[0] < target_ch:
                    wf = wf.repeat(target_ch // wf.shape[0] + 1, 1)[:target_ch, :]
                elif wf.shape[0] > target_ch:
                    wf = wf[:target_ch, :]
                    
                return wf

            wf_a = norm_audio(audio_a, frames_a.shape[0])
            wf_b = norm_audio(audio_b, frames_b.shape[0])

            # Load Sound.MP3 instead of complete silence
            silence_samples = int(duration_seconds * target_sr)
            
            if has_sound_file:
                sfx_wf, sfx_sr = torchaudio.load(sound_path)
                sfx_wf = sfx_wf.to(device=device)
                
                # Resample if needed
                if sfx_sr != target_sr:
                    import torchaudio.transforms as T
                    resampler = T.Resample(sfx_sr, target_sr, dtype=sfx_wf.dtype).to(device=device)
                    sfx_wf = resampler(sfx_wf)
                
                # Match channels
                if sfx_wf.shape[0] < target_ch:
                    sfx_wf = sfx_wf.repeat(target_ch // sfx_wf.shape[0] + 1, 1)[:target_ch, :]
                elif sfx_wf.shape[0] > target_ch:
                    sfx_wf = sfx_wf[:target_ch, :]
                    
                # Fix duration (trim or pad to exactly silence_samples)
                wf_silence = torch.zeros(target_ch, silence_samples, device=device, dtype=dtype)
                copy_len = min(sfx_wf.shape[1], silence_samples)
                wf_silence[:, :copy_len] = sfx_wf[:, :copy_len]
            else:
                wf_silence = torch.zeros(target_ch, silence_samples, device=device, dtype=dtype)

            # Join audio waveforms together along the time axis (dim=1)
            merged_waveform = torch.cat([wf_a, wf_silence, wf_b], dim=1)

            # Restore the batch dimension: [1, C, L]
            merged_waveform = merged_waveform.unsqueeze(0)

            # Important: always return audio on CPU, float32, and contiguous memory 
            # so external C++ subprocesses (like ffmpeg/torchaudio) don't hang
            final_audio = {
                "waveform": merged_waveform.contiguous().cpu().float(),
                "sample_rate": target_sr
            }

        new_video = InputImpl.VideoFromComponents(
            Types.VideoComponents(
                images=all_frames,
                audio=final_audio,
                frame_rate=Fraction(fps),
            )
        )

        return io.NodeOutput(new_video)
