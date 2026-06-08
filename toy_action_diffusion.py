#!/usr/bin/env python3
"""
2D Toy Action Diffusion
=======================
Minimal DDPM on action trajectories for a 2D pick-and-place task.

Observation : [gx, gy, ox, oy, tx, ty]
Action seq  : (H, 3)  ←  [dx, dy, grip] per step

Usage
-----
  python toy_action_diffusion.py           # train + eval
  python toy_action_diffusion.py --eval    # eval only (loads action_diff.pt)
  python toy_action_diffusion.py --smoke   # 2-min smoke test
"""

import math, os, sys
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader

# ── Config ────────────────────────────────────────────────────────────────────
DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"
H          = 16        # action horizon
OBS_DIM    = 6
ACT_DIM    = 3         # (dx, dy, grip)
T          = 100       # diffusion timesteps
BETA_START = 1e-4
BETA_END   = 2e-2
N_TRAIN    = 50_000
BATCH      = 256
EPOCHS     = 500
LR         = 1e-4
EMBED_DIM  = 256
SAVE_PATH  = "action_diff.pt"

# ── DDPM noise schedule ───────────────────────────────────────────────────────
betas      = torch.linspace(BETA_START, BETA_END, T).to(DEVICE)
alphas     = 1.0 - betas
alpha_bars = torch.cumprod(alphas, dim=0)          # ᾱ_t  (T,)


def q_sample(x0: torch.Tensor, t: torch.Tensor, noise=None):
    """Forward diffusion: x_t = √ᾱ_t x_0 + √(1-ᾱ_t) ε"""
    if noise is None:
        noise = torch.randn_like(x0)
    ab = alpha_bars[t][:, None, None]              # (B, 1, 1)
    return ab.sqrt() * x0 + (1 - ab).sqrt() * noise, noise


# ── Data generation ───────────────────────────────────────────────────────────
def make_trajectory(gripper: np.ndarray, obj: np.ndarray,
                    target: np.ndarray, noise_std: float = 0.02) -> np.ndarray:
    """
    Four-phase pick-and-place:
      Phase 1 (H//4 steps) — approach object,  grip=0
      Phase 2 (1 step)     — close gripper,    grip=1
      Phase 3 (H-H//4-2)  — carry to target,  grip=1
      Phase 4 (1 step)     — release,          grip=0
    """
    H4   = H // 4          # 4 steps for approach
    rest = H - H4 - 2      # 10 steps for carry  (total = 16)
    acts = []
    pos  = gripper.copy()

    for i in range(H4):                            # approach
        frac = 1.0 / (H4 - i)
        d = (obj - pos) * frac
        acts.append([d[0], d[1], 0.0])
        pos += d

    acts.append([0.0, 0.0, 1.0])                  # grab
    pos = obj.copy()

    for i in range(rest):                          # carry
        frac = 1.0 / (rest - i)
        d = (target - pos) * frac
        acts.append([d[0], d[1], 1.0])
        pos += d

    acts.append([0.0, 0.0, 0.0])                  # release

    acts = np.array(acts, dtype=np.float32)        # (H, 3)
    assert len(acts) == H
    acts[:, :2] += np.random.randn(H, 2).astype(np.float32) * noise_std
    return acts


class GraspDataset(Dataset):
    def __init__(self, n: int = N_TRAIN, seed: int = 42):
        rng  = np.random.default_rng(seed)
        g    = rng.uniform(-1, 1, (n, 2)).astype(np.float32)
        o    = rng.uniform(-1, 1, (n, 2)).astype(np.float32)
        tgt  = rng.uniform(-1, 1, (n, 2)).astype(np.float32)
        acts = np.stack([make_trajectory(g[i], o[i], tgt[i]) for i in range(n)])
        self.obs  = torch.from_numpy(np.concatenate([g, o, tgt], axis=1))
        self.acts = torch.from_numpy(acts)

    def __len__(self):
        return len(self.obs)

    def __getitem__(self, i):
        return self.obs[i], self.acts[i]


# ── Model: 1-D Temporal U-Net with FiLM conditioning ─────────────────────────
def sinusoidal_emb(t: torch.Tensor, dim: int) -> torch.Tensor:
    """Standard sinusoidal time embedding → (B, dim)"""
    half = dim // 2
    freq = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    args = t.float()[:, None] * freq[None]
    return torch.cat([args.sin(), args.cos()], dim=-1)


class FiLMBlock(nn.Module):
    """
    Pre-activation residual 1-D conv block.
    Conditioning applied as FiLM (scale + shift) after the first activation.

    Layout: norm1→mish→conv1 → FiLM(scale/shift) → norm2→mish→conv2 → +residual
    """
    def __init__(self, ch: int, cond_dim: int):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, ch)
        self.conv1 = nn.Conv1d(ch, ch, 3, padding=1)
        self.norm2 = nn.GroupNorm(8, ch)
        self.conv2 = nn.Conv1d(ch, ch, 3, padding=1)
        self.film  = nn.Linear(cond_dim, 2 * ch)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        g, b = self.film(cond).chunk(2, dim=-1)    # (B, ch) each
        g    = g.unsqueeze(-1) + 1.0               # residual scale
        b    = b.unsqueeze(-1)
        h    = self.conv1(F.mish(self.norm1(x)))   # (B, ch, L)
        h    = g * F.mish(self.norm2(h)) + b
        h    = self.conv2(h)
        return x + h


class DownBlock(nn.Module):
    """Project → FiLM-residual → [skip] → stride-2 downsample"""
    def __init__(self, ic: int, oc: int, cond_dim: int):
        super().__init__()
        self.proj  = nn.Conv1d(ic, oc, 1)
        self.block = FiLMBlock(oc, cond_dim)
        self.down  = nn.Conv1d(oc, oc, 2, stride=2)

    def forward(self, x, cond):
        x    = self.block(self.proj(x), cond)
        skip = x
        return self.down(x), skip


class UpBlock(nn.Module):
    """stride-2 upsample → cat(skip) → project → FiLM-residual"""
    def __init__(self, ic: int, sc: int, oc: int, cond_dim: int):
        super().__init__()
        self.up    = nn.ConvTranspose1d(ic, ic, 2, stride=2)
        self.proj  = nn.Conv1d(ic + sc, oc, 1)
        self.block = FiLMBlock(oc, cond_dim)

    def forward(self, x, skip, cond):
        x = torch.cat([self.up(x), skip], dim=1)
        return self.block(self.proj(x), cond)


class TemporalUNet(nn.Module):
    """
    Noise predictor  εθ(x_t, t, obs).

    Tensor shapes (B=batch, H=horizon, A=act_dim, L=spatial):
      in  x_t : (B, H, A)
          t   : (B,)   long
          obs : (B, OBS_DIM)
      out ε   : (B, H, A)

    U-Net spatial path (Conv1d treats H as the spatial dim):
      (B, A, 16) → 64 ch → [s1,(B,64,16)]  → 64 ch, 8
                          → [s2,(B,128, 8)] → 128 ch, 4
                                              bottleneck ×2
                          ← cat s2          → 128 ch, 8
                          ← cat s1          → 64 ch, 16
                                            → (B, A, 16)
    """
    def __init__(self, act_dim=ACT_DIM, obs_dim=OBS_DIM,
                 C=(64, 128), embed_dim=EMBED_DIM):
        super().__init__()
        c0, c1 = C
        cd = embed_dim

        self.time_mlp = nn.Sequential(
            nn.Linear(embed_dim, embed_dim), nn.Mish(),
            nn.Linear(embed_dim, embed_dim),
        )
        self.obs_mlp = nn.Sequential(
            nn.Linear(obs_dim, embed_dim), nn.Mish(),
            nn.Linear(embed_dim, embed_dim),
        )

        self.in_proj  = nn.Conv1d(act_dim, c0, 1)
        self.down1    = DownBlock(c0, c0, cd)       # 64→64, H→H/2
        self.down2    = DownBlock(c0, c1, cd)       # 64→128, H/2→H/4
        self.mid1     = FiLMBlock(c1, cd)
        self.mid2     = FiLMBlock(c1, cd)
        self.up1      = UpBlock(c1, c1, c1, cd)    # 128+128→128, H/4→H/2
        self.up2      = UpBlock(c1, c0, c0, cd)    # 128+64→64, H/2→H
        self.out_proj = nn.Conv1d(c0, act_dim, 1)

    def forward(self, x, t, obs):
        cond   = self.time_mlp(sinusoidal_emb(t, EMBED_DIM)) + self.obs_mlp(obs)

        x      = self.in_proj(x.permute(0, 2, 1))  # (B, c0, H)
        x, s1  = self.down1(x, cond)
        x, s2  = self.down2(x, cond)
        x      = self.mid1(x, cond)
        x      = self.mid2(x, cond)
        x      = self.up1(x, s2, cond)
        x      = self.up2(x, s1, cond)
        return self.out_proj(x).permute(0, 2, 1)   # (B, H, act_dim)


# ── Training ──────────────────────────────────────────────────────────────────
def train(n_train=N_TRAIN, epochs=EPOCHS, batch=BATCH):
    print(f"Device : {DEVICE}")
    print(f"N_train: {n_train}  |  Epochs: {epochs}  |  Batch: {batch}")

    ds     = GraspDataset(n_train)
    loader = DataLoader(ds, batch_size=batch, shuffle=True,
                        num_workers=4, pin_memory=(DEVICE == "cuda"))
    model  = TemporalUNet().to(DEVICE)
    opt    = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    sched  = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Params : {n_params / 1e3:.1f}K")

    losses = []
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for obs, act in loader:
            obs, act = obs.to(DEVICE), act.to(DEVICE)
            t        = torch.randint(0, T, (act.shape[0],), device=DEVICE)
            xt, eps  = q_sample(act, t)
            loss     = F.mse_loss(model(xt, t, obs), eps)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item()
        sched.step()
        total /= len(loader)
        losses.append(total)
        if epoch % 50 == 0:
            print(f"  epoch {epoch:4d}/{epochs}  loss = {total:.5f}")

    torch.save(model.state_dict(), SAVE_PATH)
    losses = np.array(losses)
    np.save("losses.npy", losses)
    print(f"Saved {SAVE_PATH}")
    return model, losses


# ── Sampling ──────────────────────────────────────────────────────────────────
@torch.no_grad()
def ddpm_sample(model: nn.Module, obs: torch.Tensor) -> torch.Tensor:
    """Full DDPM reverse (T steps); obs (B, OBS_DIM) → actions (B, H, ACT_DIM)"""
    model.eval()
    B = obs.shape[0]
    x = torch.randn(B, H, ACT_DIM, device=DEVICE)
    for step in reversed(range(T)):
        t_b  = torch.full((B,), step, device=DEVICE, dtype=torch.long)
        eps  = model(x, t_b, obs)
        ab   = alpha_bars[step]
        ab_p = alpha_bars[step - 1] if step > 0 else torch.ones(1, device=DEVICE)
        bt   = betas[step]
        x0   = ((x - (1 - ab).sqrt() * eps) / ab.sqrt()).clamp(-2.0, 2.0)
        if step == 0:
            x = x0
        else:
            var  = bt * (1 - ab_p) / (1 - ab)
            mean = (ab_p.sqrt() * bt    / (1 - ab) * x0
                  + alphas[step].sqrt() * (1 - ab_p) / (1 - ab) * x)
            x    = mean + var.sqrt() * torch.randn_like(x)
    return x


@torch.no_grad()
def ddim_sample(model: nn.Module, obs: torch.Tensor,
                ddim_steps: int = 20) -> torch.Tensor:
    """Deterministic DDIM (η=0, 20 steps by default)."""
    model.eval()
    B    = obs.shape[0]
    x    = torch.randn(B, H, ACT_DIM, device=DEVICE)
    taus = torch.linspace(T - 1, 0, ddim_steps).long().tolist()
    for i, step in enumerate(taus):
        t_b  = torch.full((B,), step, device=DEVICE, dtype=torch.long)
        eps  = model(x, t_b, obs)
        ab   = alpha_bars[step]
        ab_p = (alpha_bars[taus[i + 1]] if i + 1 < len(taus)
                else torch.ones(1, device=DEVICE))
        x0   = ((x - (1 - ab).sqrt() * eps) / ab.sqrt()).clamp(-2.0, 2.0)
        x    = ab_p.sqrt() * x0 + (1 - ab_p).sqrt() * eps
    return x


# ── Physics simulation ─────────────────────────────────────────────────────────
def simulate(obs_np: np.ndarray, acts_np: np.ndarray):
    """
    Step through the action sequence and track gripper + object.
    Returns (gripper_path, final_obj_pos, task_success).
    Task is successful when the object ends up within 0.3 of target.
    """
    gx, gy, ox, oy, tx, ty = obs_np
    pos     = np.array([gx, gy], dtype=np.float32)
    obj_pos = np.array([ox, oy], dtype=np.float32)
    tgt_pos = np.array([tx, ty], dtype=np.float32)
    path    = [pos.copy()]
    grabbed = False

    for dx, dy, grip in acts_np:
        pos = pos + np.array([dx, dy], dtype=np.float32)
        if not grabbed and grip > 0.5 and np.linalg.norm(pos - obj_pos) < 0.25:
            grabbed = True
        if grabbed and grip > 0.5:
            obj_pos = pos.copy()
        elif grabbed and grip <= 0.5:
            grabbed = False
        path.append(pos.copy())

    success = bool(np.linalg.norm(obj_pos - tgt_pos) < 0.3)
    return np.array(path), obj_pos, success


# ── Evaluation & visualisation ────────────────────────────────────────────────
def evaluate(model: nn.Module, n: int = 6, seed: int = 0,
             use_ddim: bool = True) -> None:
    rng       = np.random.default_rng(seed)
    sample_fn = ddim_sample if use_ddim else ddpm_sample
    successes = 0

    fig, axes = plt.subplots(2, n, figsize=(4 * n, 8))
    for i in range(n):
        g   = rng.uniform(-1, 1, 2).astype(np.float32)
        o   = rng.uniform(-1, 1, 2).astype(np.float32)
        tgt = rng.uniform(-1, 1, 2).astype(np.float32)
        obs_np  = np.concatenate([g, o, tgt])
        gt_act  = make_trajectory(g, o, tgt, noise_std=0.0)
        obs_t   = torch.from_numpy(obs_np[None]).to(DEVICE)
        gen_act = sample_fn(model, obs_t)[0].cpu().numpy()

        _, _, gen_ok = simulate(obs_np, gen_act)
        successes += int(gen_ok)

        for row, (act, label, color) in enumerate([
            (gt_act,  "GT",  "steelblue"),
            (gen_act, "Gen", "tomato"),
        ]):
            ax = axes[row, i]
            path, final_obj, ok = simulate(obs_np, act)
            gx, gy, ox, oy, tx, ty = obs_np

            # trajectory
            ax.plot(path[:, 0], path[:, 1], "-", color=color, lw=1.5, zorder=3)
            ax.scatter(gx,  gy,  s=70,  c="limegreen",  zorder=5, label="start")
            ax.scatter(ox,  oy,  s=70,  c="royalblue",  zorder=5,
                       marker="s", label="object")
            ax.scatter(tx,  ty,  s=100, c="orange",     zorder=5,
                       marker="*", label="target")
            ax.scatter(*final_obj, s=55, c="royalblue", zorder=6,
                       alpha=0.5, marker="D", label="obj final")

            status = (" ✓" if ok else " ✗") if row == 1 else ""
            ax.set_title(f"{label} {i+1}{status}", fontsize=9)
            ax.set_xlim(-1.7, 1.7); ax.set_ylim(-1.7, 1.7)
            ax.set_aspect("equal"); ax.grid(True, alpha=0.3)
            if row == 0 and i == 0:
                ax.legend(fontsize=7, loc="upper left")

    method = "DDIM-20" if use_ddim else f"DDPM-{T}"
    fig.suptitle(
        f"Action Diffusion ({method})  |  Task success: {successes}/{n}",
        fontsize=13,
    )
    fig.tight_layout()
    fig.savefig("trajectories.png", dpi=150, bbox_inches="tight")
    print(f"Saved trajectories.png  (success {successes}/{n})")

    if os.path.exists("losses.npy"):
        losses = np.load("losses.npy")
        fig2, ax2 = plt.subplots(figsize=(7, 3.5))
        ax2.semilogy(losses)
        ax2.set(xlabel="Epoch", ylabel="MSE (log scale)", title="Training loss")
        ax2.grid(True)
        fig2.tight_layout()
        fig2.savefig("loss.png", dpi=150)
        print("Saved loss.png")


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    smoke = "--smoke" in sys.argv
    eval_only = "--eval" in sys.argv

    if smoke:
        print("=== SMOKE TEST (N=2000, epochs=10) ===")
        m, _ = train(n_train=2_000, epochs=10, batch=64)
        evaluate(m, n=4)
    elif eval_only:
        m = TemporalUNet().to(DEVICE)
        m.load_state_dict(torch.load(SAVE_PATH, map_location=DEVICE))
        print(f"Loaded {SAVE_PATH}")
        evaluate(m)
    else:
        m, _ = train()
        evaluate(m)
