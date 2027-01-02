"""Batched engine: the equations of physics.render, many pings and rays at a time.

Use it through Simulator(engine="fast"). Output modes, files on disk, streaming and shared ground are internal and not tested here.
"""
from __future__ import annotations

import math
import time
import warnings
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from .memory import query_torch_cuda_memory, select_safe_chunk_pings
from .rng import (
    COMP_NOISE,
    COMP_SPECKLE,
    draw_complex_gaussian_pings,
    draw_on_device,
    draw_ping_gain_db,
)
from .speckle import AcceleratedOverlapSpeckle
from .terrain import PersistentTerrain

VALID_OUTPUT_MODES = ("full", "amplitude", "ml", "navigation", "gpu_tensor")


def safe_store_recording(recording, amp_np: np.ndarray, fixed: bool = False, global_uint_middle: Optional[float] = None) -> np.ndarray:
    """Recorder format, safe for an empty record; optional common scale for records written in parts."""
    if getattr(recording, "number_format", "float") == "uint":
        if not np.any(amp_np > 0):
            return np.zeros(amp_np.shape, dtype=np.uint16)
        if global_uint_middle is not None:
            top = 2 ** recording.bits - 1
            return np.clip(np.floor(amp_np * recording.uint_median / global_uint_middle), 0, top)
    return recording.store(amp_np, fixed=fixed)


def _compute_global_positive_median(arr, scale: float, chunk: int) -> float:
    """Exact global median over positive elements of a memmap/array divided by `scale`."""
    n = arr.shape[0]
    pos_chunks = []
    for i in range(0, n, chunk):
        a_c = np.asarray(arr[i : min(i + chunk, n)], dtype=np.float64) / scale
        pos = a_c[a_c > 0]
        if pos.size > 0:
            pos_chunks.append(pos)
    if not pos_chunks:
        return 1.0
    all_pos = np.concatenate(pos_chunks)
    return float(np.median(all_pos))


class PrecomputedSession:
    """Persistent scene + instrument + waveform FFT + optional Fresnel table session ."""

    def __init__(
        self,
        ss_mod,
        scene,
        ins,
        terrain_seed: int = 0,
        device: str = "cpu",
        numerics=None,
        experimental=None,
        fft_precision: str = "complex64",
        shared_ground: Optional[PersistentTerrain] = None,
    ):
        self.ss = ss_mod
        self.scene = scene
        self.ins = ins
        self.terrain_seed = int(terrain_seed)
        self.dev = torch.device(device)
        self.is_cuda = (self.dev.type == "cuda")
        self.numerics = numerics or ss_mod.physics.Numerics()
        self.experimental = experimental or ss_mod.Experimental()
        self.fft_precision = fft_precision

        self.c = scene.speed()
        self.f = ins.waveform.center_hz
        self.lam = self.c / self.f
        self.dt = ins.recording.interval(self.c)
        self.ns = ins.recording.samples
        self.dr = self.c * self.dt / 2.0
        self.rmax = self.ns * self.dr
        res = (
            self.c * ins.waveform.duration_s / 2.0
            if not hasattr(ins.waveform, "f0_hz")
            else self.c / 2.0 / ins.waveform.bandwidth_hz
        )
        self.sub = max(1, math.ceil(self.dr / (res / 1.5)))
        self.de = self.dr / self.sub
        self.alpha = scene.water.absorption(self.f / 1e3)
        self.CLASSES = (ss_mod.SEDIMENT, ss_mod.MIXED, ss_mod.ROCK, ss_mod.MUD, ss_mod.UNKNOWN)
        self.classes_t = torch.tensor(self.CLASSES, device=self.dev, dtype=torch.uint8)

        # Shared immutable terrain cache
        self.ground = shared_ground if shared_ground is not None else PersistentTerrain(scene, self.terrain_seed, self.dev, self.f / 1e3, ss_mod, self.experimental.rock_fine)
        made = (scene.seabed, scene.scattering, self.f, self.terrain_seed, self.experimental.rock_fine)
        if shared_ground is None:
            self.ground.made_for = made
        elif self.ground.made_for != made:
            raise ValueError("shared_ground was built for another seabed, scattering, frequency, terrain_seed or rock_fine")
        self._owns_ground = (shared_ground is None)

        self.length = self.experimental.antenna_m or ins.beam.aperture(self.lam)
        broad = {"uniform": 1.0, "taylor": 1.45, "hann": 2.0, "gauss": 2.0}[self.experimental.taper]
        self.theta = math.asin(min(1.0, broad * self.lam / self.length))
        self.sin_theta = math.sin(self.theta)
        self.near = self.experimental.near_field_beam or ins.beam.has_near_field(self.lam)
        self.margin = 0.75 * self.length if self.near else 0.0
        if (self.near or self.experimental.in_ping is not None) and self.theta > 1.3:
            raise ValueError(ss_mod.physics.WIDE_BEAM)
        self.u_np = self.numerics.u()
        self.u_t = torch.tensor(self.u_np, device=self.dev, dtype=torch.float64)
        self.pat_far_t = torch.tensor(
            [ins.beam.horizontal_power(float(uq) * self.sin_theta, self.lam) for uq in self.u_np],
            device=self.dev, dtype=torch.float32,
        )
        self.cells_t = (torch.arange(self.ns, device=self.dev, dtype=torch.float64) + 0.5) * self.dr
        self.edges = np.r_[0.0, np.geomspace(4.0, max(self.rmax, 5.0), 25)]

        self.ov = ss_mod.physics.signal_samples(self.sub, ins.waveform)
        self.fs = self.ov / self.dt
        delay, p_np = ins.waveform.response(self.fs)
        h_np = ins.waveform.receive_filter(self.fs)
        h_np = h_np / np.sqrt((np.abs(h_np) ** 2).sum())
        self.pad = len(p_np)
        self.m_fft = 1 << int(math.ceil(math.log2(self.ns * self.ov + 2 * self.pad)))
        self.cdtype = torch.complex64 if fft_precision == "complex64" else torch.complex128
        self.rdtype = torch.float32 if fft_precision == "complex64" else torch.float64
        self.first_idx, spec = ss_mod.physics.output_grid(self.ov, ins.waveform, np.fft.fft(p_np, self.m_fft))
        self.spec_t = torch.tensor(spec, device=self.dev, dtype=self.cdtype)
        self.noise_spec_t = torch.fft.fft(torch.tensor(h_np, device=self.dev, dtype=self.cdtype), n=self.m_fft)
        self.lead = int(round(-delay[0] * self.fs))
        self.fine_t = torch.tensor(np.arange(self.ns * self.ov) * self.sub // self.ov, device=self.dev, dtype=torch.long)
        self.share_f = float(self.sub) / float(self.ov)
        self.speckle_bins = np.minimum(
            np.searchsorted(self.edges, (np.arange(self.ns * self.ov) + 0.5) * self.c * self.dt / 2.0 / self.ov, side="right") - 1,
            len(self.edges) - 2,
        )

        self.sigma2 = ss_mod.physics._noise_power(ins, scene, self.c, self.lam, self.c * self.dt / 2.0 / self.ov,
                                                  float(self.ground.power_t[ss_mod.SEDIMENT].item()), self.u_np)

        self.r_np = (np.arange(self.ns) + 0.5) * self.c * self.dt / 2.0
        tvg_np = {
            "none": 0 * self.r_np,
            "spreading": 40 * np.log10(self.r_np),
            "full": 40 * np.log10(self.r_np) + 2 * self.alpha * self.r_np,
        }[ins.receiver.tvg] + ins.receiver.gain_slope_db_m * self.r_np
        self.tvg_t = torch.tensor(tvg_np, device=self.dev, dtype=self.rdtype)

        r0 = ins.receiver.snr_range_m
        sc_abs = math.sqrt(
            ss_mod.physics._reference_power(ins, scene, self.c, self.lam, r0, self.c * self.dt / 2.0 / self.ov, 1.0, self.u_np, ideal=True)
        )
        sc_abs *= 1.0 if ins.receiver.tvg == "none" else r0**2
        self.fixed_scale = float(sc_abs)

        self._borders_reach = -1.0
        self._table_far = -1.0
        self.table = None
        self.one = None
        self.nodes_t = None
        self._yy_cache: dict[int, torch.Tensor] = {}

    def get_yy(self, ne: int) -> torch.Tensor:
        if ne not in self._yy_cache:
            self._yy_cache[ne] = (torch.arange(ne, device=self.dev, dtype=torch.float64) + 0.5) * self.de
        return self._yy_cache[ne]

    def ensure_borders(self, far: float):
        if self.numerics.sub > 1:
            reach = self.de + 2.0 / self.numerics.rays * (far * (self.sin_theta) + self.margin)
            if reach > self._borders_reach:
                self.ground.mark_borders(reach)
                self._borders_reach = reach

    def ensure_beam_tables(self, far: float):
        exp = self.experimental
        if not (self.near or exp.in_ping is not None):
            return
        if self._table_far >= far and (self.table is not None or self.one is not None):
            return
        nodes = np.geomspace(0.3, 2.0 * far, 400)
        half = nodes * self.sin_theta + self.margin
        if exp.in_ping is None:
            self.table = self.ss.physics._two_way_table(self.lam, nodes, half, self.u_np, self.length, exp.taper, self.dev)
            self.one = None
        else:
            self.one = self.ss.physics._one_way_table(self.lam, nodes, half, self.length, exp.taper, self.near, self.dev)
            self.table = None
        self.nodes_t = torch.tensor(np.log(nodes), device=self.dev, dtype=torch.float64)
        self._table_far = far


@torch.inference_mode()
def render_fast(
    ss_mod,
    scene,
    track,
    ins,
    seed: int = 0,
    terrain_seed: int = 0,
    device: str = "cpu",
    experimental=None,
    chunk_pings: Optional[int] = None,
    sides=(-1, 1),
    numerics=None,
    normalize: bool = True,
    soft_labels: bool = False,
    batch_rays: Optional[bool] = None,
    vectorize_sub: bool = True,
    fft_precision: str = "complex64",
    external_grain: Optional[np.ndarray] = None,
    external_noise: Optional[np.ndarray] = None,
    ping_index_offset: int = 0,
    session: Optional[PrecomputedSession] = None,
    memmap_dir: Optional[str] = None,
    return_profile: bool = False,
    stream_state: Optional[dict] = None,
    fixed_far_m: Optional[float] = None,
    max_vram_gib: float = 5.5,
    use_legacy_engine: bool = False,
    output_mode: str = "full",
    gpu_native_rng: bool = False,
    capture_power_out: Optional[np.ndarray] = None,
):
    """
    One line on a processor or a graphics card.
    - `output_mode` in ("full", "amplitude", "ml", "navigation", "gpu_tensor"):
      never alters physical amplitude; `gpu_tensor` returns a dict of GPU-resident PyTorch tensors.
    - Optional `gpu_native_rng=True` draws speckle/noise directly on GPU.
    """
    if output_mode not in VALID_OUTPUT_MODES:
        raise ValueError(f"output_mode must be one of {VALID_OUTPUT_MODES}, got {output_mode!r}")

    if use_legacy_engine:
        exp_eff = experimental or ss_mod.Experimental()
        mode = "experimental" if exp_eff.used() else "physics"
        return ss_mod.Simulator(
            ins, mode=mode, experimental=exp_eff, numerics=numerics or ss_mod.physics.Numerics(),
            normalize=normalize, soft_labels=soft_labels,
        ).simulate(scene, track, seed=seed, terrain_seed=terrain_seed, device=device)

    do_prof = bool(return_profile)
    t0_all = time.perf_counter() if do_prof else 0.0
    prof = {"setup_s": 0.0, "ray_geom_s": 0.0, "receive_fft_s": 0.0, "transfer_s": 0.0, "store_image_s": 0.0}

    dev = torch.device(device)
    is_cuda = (dev.type == "cuda")
    if is_cuda and not torch.cuda.is_available():
        raise RuntimeError("device='cuda' requested but torch.cuda.is_available() is False")
    if is_cuda and do_prof:
        torch.cuda.reset_peak_memory_stats(dev)
        torch.cuda.synchronize(dev)

    if session is None:
        session = PrecomputedSession(
            ss_mod, scene, ins, terrain_seed=terrain_seed, device=device,
            numerics=numerics, experimental=experimental, fft_precision=fft_precision,
        )
    exp = session.experimental
    num = session.numerics
    n = len(track)
    ns, sub, de, rmax = session.ns, session.sub, session.de, session.rmax
    fold = exp.range_ambiguity

    if fold and stream_state is not None and fixed_far_m is None:
        raise ValueError("a line in parts with range_ambiguity needs fixed_far_m: record length plus the longest ping interval, as range")
    prev_t = stream_state.get("prev_t") if stream_state is not None else None
    if prev_t is not None:
        dt0 = float(track.t[0] - prev_t)
        if dt0 * session.c / 2.0 < rmax * (1 - 1e-9):
            raise ValueError("a ping starts before the previous record ends")
        step = np.r_[dt0, np.diff(track.t)] * session.c / 2.0
    else:
        step = np.r_[np.inf, np.diff(track.t)] * session.c / 2.0
    if n > 1 and step[1:].min() < rmax * (1 - 1e-9):
        raise ValueError("a ping starts before the previous record ends")

    finite_steps = step[np.isfinite(step)]
    max_needed_far = rmax + (float(finite_steps.max()) if fold and len(finite_steps) > 0 else 0.0)
    if fixed_far_m is not None:
        if fold and max_needed_far > float(fixed_far_m) + 1e-6:
            raise ValueError(
                f"Actual ambiguity range {max_needed_far:.2f} m exceeds fixed_far_m={fixed_far_m:.2f} m; "
                f"increase max_ambiguity_step_s."
            )
        far = float(fixed_far_m)
    else:
        far = max_needed_far
    ne, keep = int(math.ceil(far / de)), ns * sub
    session.ensure_borders(far)
    session.ensure_beam_tables(far)

    if session.near and exp.in_ping is not None:
        P, g_ = ss_mod.physics, session.ground
        flat = lambda q: torch.tensor(q, device=dev, dtype=torch.float64)[:, None]
        lowest = max(float((torch.tensor(track.z, device=dev) - g_.reference.base(flat(track.x), flat(track.y))[:, 0]).min()), 0.3)
        wide_by = {"uniform": 1.0, "taylor": 1.45, "hann": 2.0, "gauss": 2.0}[exp.taper]
        if num.rays < 21 or P.rays_reach_from(num.rays, session.length, session.lam, wide_by) > lowest:
            warnings.warn(f"{num.rays} rays may undersample the near-field beam of a moving sonar; "
                          f"{P.rays_needed(lowest, session.length, session.lam, wide_by)} are enough at {lowest:.0f} m", stacklevel=2)

    if batch_rays is None:
        batch_rays = bool(is_cuda)

    chunk = select_safe_chunk_pings(
        n_pings=n, n_rays=num.rays, n_energy_cells=ne,
        world_shape=scene.world.depth.shape, n_samples=ns,
        max_vram_gib=max_vram_gib, requested=chunk_pings if chunk_pings is not None else (64 if is_cuda else 32),
        batch_rays=batch_rays, soft_labels=soft_labels,
        has_relief=(session.ground.relief is not None),
        near_field_or_inping=(session.near or exp.in_ping is not None),
        raise_on_oom=is_cuda,
    )

    yy = session.get_yy(ne)
    lf, ls, ld = ins.lever_m

    move = exp.in_ping
    table, one, nodes_t = session.table, session.one, session.nodes_t
    wide = (table is not None) or (one is not None)
    edges = session.edges

    pose_track = track
    pose_offset = 0
    if move is not None and stream_state is not None:
        pp = stream_state.get("prev_pose")
        np_next = stream_state.get("next_pose")
        t_parts, x_parts, y_parts, z_parts, h_parts, p_parts, r_parts = [], [], [], [], [], [], []
        if pp is not None:
            t_parts.append(np.array([pp["t"]])); x_parts.append(np.array([pp["x"]])); y_parts.append(np.array([pp["y"]]))
            z_parts.append(np.array([pp["z"]])); h_parts.append(np.array([pp["heading"]])); p_parts.append(np.array([pp["pitch"]])); r_parts.append(np.array([pp["roll"]]))
            pose_offset = 1
        t_parts.append(track.t); x_parts.append(track.x); y_parts.append(track.y)
        z_parts.append(track.z); h_parts.append(track.heading); p_parts.append(track.pitch); r_parts.append(track.roll)
        if np_next is not None:
            t_parts.append(np.array([np_next["t"]])); x_parts.append(np.array([np_next["x"]])); y_parts.append(np.array([np_next["y"]]))
            z_parts.append(np.array([np_next["z"]])); h_parts.append(np.array([np_next["heading"]])); p_parts.append(np.array([np_next["pitch"]])); r_parts.append(np.array([np_next["roll"]]))
        if pp is not None or np_next is not None:
            pose_track = ss_mod.Trajectory(
                t=np.concatenate(t_parts), x=np.concatenate(x_parts), y=np.concatenate(y_parts),
                z=np.concatenate(z_parts), heading=np.concatenate(h_parts), pitch=np.concatenate(p_parts), roll=np.concatenate(r_parts),
            )

    if stream_state is not None and stream_state.get("prev_pose") is not None and not stream_state.get("prev_pose_is_synthetic", False):
        pp = stream_state["prev_pose"]
        dx0 = float(math.hypot(track.x[0] - pp["x"], track.y[0] - pp["y"]))
        along_base = float(stream_state.get("cum_along_m", 0.0)) + dx0
        along = along_base + np.r_[0.0, np.cumsum(np.hypot(np.diff(track.x), np.diff(track.y)))]
    else:
        along = np.r_[0.0, np.cumsum(np.hypot(np.diff(track.x), np.diff(track.y)))]

    centres = None
    if exp.overlap_speckle:
        if pose_track is track:
            centres = ss_mod.physics.phase_centres(track, move, edges, session.c, along[0])
        else:                                                     # a part of a line: its neighbours give the speed at both ends
            centres = ss_mod.physics.phase_centres(pose_track, move, edges, session.c)[pose_offset : pose_offset + n]
            centres = centres + along[0] - np.hypot(*(np.diff(getattr(pose_track, q)[: pose_offset + 1]).sum() for q in "xy"))
        head = np.unwrap(np.radians(track.heading))

    n_sides = len(sides)
    need_gt = output_mode in ("full", "ml", "gpu_tensor")
    need_xy = output_mode in ("full", "ml")
    need_gpu_out = (output_mode == "gpu_tensor")

    mdir = Path(memmap_dir) if (memmap_dir is not None and not need_gpu_out) else None
    if need_gpu_out:
        amp_gpu_out = torch.empty((n, n_sides, ns), device=dev, dtype=session.rdtype)
        mean_gpu_out = torch.empty((n, n_sides, ns), device=dev, dtype=torch.float32)
        label_gpu_out = torch.full((n, n_sides, ns), ss_mod.UNKNOWN, device=dev, dtype=torch.uint8)
        shadow_gpu_out = torch.zeros((n, n_sides, ns), device=dev, dtype=torch.bool)
        first_out = np.full((n, n_sides), np.nan)
        alt_out = np.empty(n)
        amp_out = mean_out = label_out = shadow_out = gx_out = gy_out = share_out = sight_out = None
    elif mdir is not None:
        mdir.mkdir(parents=True, exist_ok=True)
        amp_out = np.memmap(mdir / "amp_raw.dat", dtype=np.float64, mode="w+", shape=(n, n_sides, ns))
        mean_out = np.memmap(mdir / "expected_power.dat", dtype=np.float32, mode="w+", shape=(n, n_sides, ns))
        label_out = np.memmap(mdir / "label.dat", dtype=np.uint8, mode="w+", shape=(n, n_sides, ns)); label_out[:] = ss_mod.UNKNOWN
        shadow_out = np.memmap(mdir / "shadow.dat", dtype=bool, mode="w+", shape=(n, n_sides, ns)); shadow_out[:] = False
        gx_out = np.memmap(mdir / "x.dat", dtype=np.float64, mode="w+", shape=(n, n_sides, ns)); gx_out[:] = np.nan
        gy_out = np.memmap(mdir / "y.dat", dtype=np.float64, mode="w+", shape=(n, n_sides, ns)); gy_out[:] = np.nan
        first_out = np.memmap(mdir / "first_return.dat", dtype=np.float64, mode="w+", shape=(n, n_sides)); first_out[:] = np.nan
        alt_out = np.memmap(mdir / "altitude.dat", dtype=np.float64, mode="w+", shape=(n,))
        if soft_labels:
            share_out = np.memmap(mdir / "class_share.dat", dtype=np.float32, mode="w+", shape=(n, n_sides, ns, len(session.CLASSES))); share_out[:] = 0.0
            sight_out = np.memmap(mdir / "visible_share.dat", dtype=np.float32, mode="w+", shape=(n, n_sides, ns)); sight_out[:] = np.nan
        else:
            share_out = sight_out = None
    else:
        amp_out = np.empty((n, n_sides, ns), dtype=np.float64)
        mean_out = np.empty((n, n_sides, ns), dtype=np.float32)
        label_out = np.full((n, n_sides, ns), ss_mod.UNKNOWN, np.uint8) if need_gt else None
        shadow_out = np.zeros((n, n_sides, ns), bool) if need_gt else None
        share_out = np.zeros((n, n_sides, ns, len(session.CLASSES)), np.float32) if (soft_labels and need_gt) else None
        sight_out = np.full((n, n_sides, ns), np.nan, np.float32) if (soft_labels and need_gt) else None
        gx_out = np.full((n, n_sides, ns), np.nan) if need_xy else None
        gy_out = np.full((n, n_sides, ns), np.nan) if need_xy else None
        first_out = np.full((n, n_sides), np.nan)
        alt_out = np.empty(n)

    overlap_objs = None
    if exp.overlap_speckle:
        if stream_state is not None and stream_state.get("overlap_objs") is not None:
            overlap_objs = stream_state["overlap_objs"]
        else:
            step_m = ss_mod.aperture.Speckle.step_for(
                session.length, session.lam, ss_mod.physics.turn_range(track, move, edges, session.c, session.length))
            overlap_objs = [
                [
                    AcceleratedOverlapSpeckle(
                        ss_mod, edges, session.lam, session.length, exp.taper, [seed, 7, k, a], device=device, step=step_m
                    )
                    for a in range(ins.receiver.looks)
                ]
                for k in range(n_sides)
            ]
            if stream_state is not None:
                stream_state["overlap_objs"] = overlap_objs

    if do_prof:
        if is_cuda:
            torch.cuda.synchronize(dev)
        prof["setup_s"] = time.perf_counter() - t0_all

    rays = num.rays
    P_ = ss_mod.physics
    ground = session.ground
    carry_in_map = stream_state.get("carry") if stream_state is not None else None
    carry_out_map = {}

    class _GProxy:
        base = staticmethod(ground.height)

    gproxy = _GProxy()
    poses, lost = np.empty((6, n)) if move is not None else None, 0
    sum_sq = 0.0
    count_sq = 0

    for k, sg in enumerate(sides):
        if carry_in_map is not None and k in carry_in_map:
            carry = carry_in_map[k].to(dev)
            if carry.shape[1] != ne:
                c_new = torch.zeros((1, ne), device=dev, dtype=torch.float32)
                n_cp = min(carry.shape[1], ne)
                c_new[:, :n_cp] = carry[:, :n_cp]
                carry = c_new
        else:
            carry = torch.zeros((1, ne), device=dev, dtype=torch.float32)

        for i in range(0, n, chunk):
            s = slice(i, min(i + chunk, n))
            m = s.stop - s.start
            abs_pidx = np.arange(ping_index_offset + s.start, ping_index_offset + s.stop, dtype=np.int64)

            t_r0 = time.perf_counter() if do_prof else 0.0
            h = torch.tensor(np.radians(track.heading[s]), device=dev, dtype=torch.float64)[:, None]
            th = torch.tensor(np.radians(track.pitch[s]), device=dev, dtype=torch.float64)[:, None]
            ro = torch.tensor(np.radians(track.roll[s]), device=dev, dtype=torch.float64)[:, None]
            xyz = [
                torch.tensor(track.x[s], device=dev, dtype=torch.float64)[:, None],
                torch.tensor(track.y[s], device=dev, dtype=torch.float64)[:, None],
                torch.tensor(track.z[s], device=dev, dtype=torch.float64)[:, None],
            ]
            shift = None
            shift_b_chunk = np.zeros((m, len(edges) - 1), dtype=np.float64)
            turn_b_chunk = np.zeros((m, len(edges) - 1), dtype=np.float64)
            if move is not None:
                s_pose = slice(s.start + pose_offset, s.stop + pose_offset)
                h, th, ro, xyz, shift, shift_b_chunk, turn_b_chunk = ss_mod.physics._poses(
                    move, pose_track, s_pose, sg, yy, edges, session.c, dev, gproxy, xyz, ls
                )
            elif exp.overlap_speckle:
                high = (xyz[2] - ground.height(xyz[0], xyz[1]).double()).cpu().numpy()
                turn_b_chunk = P_._turn(sg, head[s][:, None], np.radians(track.pitch[s])[:, None], high, P_._bin_range(edges))
            sh, ch = torch.sin(h), torch.cos(h)
            st, ct = torch.sin(th), torch.cos(th)
            sr, cr = torch.sin(ro), torch.cos(ro)
            right, down = ls * cr - ld * sr, ls * sr + ld * cr
            fwd, down = lf * ct + down * st, -lf * st + down * ct
            px = xyz[0] + fwd * sh + right * ch
            py = xyz[1] + fwd * ch - right * sh
            pz = xyz[2] - down
            under = ground.height(px, py).double()
            alt_chunk_t = (pz - under)[:, 0]
            alt_chunk_np = alt_chunk_t.cpu().numpy()
            if (alt_chunk_np <= 0).any():
                raise ValueError("the sonar is below the seabed")
            alt_out[s] = alt_chunk_np
            if move is not None:
                poses[:, s] = P_.pose_row(px, py, pz, h, th, ro)
            px0, py0 = px[:, :1], py[:, :1]

            e_all = torch.zeros((m, ne), device=dev, dtype=torch.float32)
            by_class = torch.zeros((len(session.CLASSES), m, ns), device=dev, dtype=torch.float64) if need_gt else None
            sx = torch.zeros((m, ns), device=dev, dtype=torch.float64) if need_xy else None
            sy = torch.zeros((m, ns), device=dev, dtype=torch.float64) if need_xy else None
            seen = torch.zeros((m, ns), device=dev, dtype=torch.float32) if need_gt else None
            area = torch.zeros((2, m, ns), device=dev, dtype=torch.float32) if (soft_labels and need_gt) else None

            if batch_rays:
                yy3 = yy[None, None, :]
                u3 = session.u_t[None, :, None]
                sh3, ch3 = sh[:, None, :], ch[:, None, :]
                st3, ct3 = st[:, None, :], ct[:, None, :]
                ro3 = ro[:, None, :]
                px3, py3, pz3 = px[:, None, :], py[:, None, :], pz[:, None, :]
                a, z, x_, y_, left = P_.on_ground(ground.height, (pz - under)[:, None, :].expand(m, rays, ne), px3, py3, pz3, yy3, sg, sh3, ch3,
                                                  st3, ct3, u3, session.sin_theta, session.margin)
                lost += left.sum()
                lab = ground.label(x_, y_)
                d_step = 0.1
                x2 = x_ + d_step * sh3
                y2 = y_ + d_step * ch3
                z2 = pz3 - ground.height(x2, y2).double()
                rise = -(z2 - z) / d_step
                z = z - ground.fine(x_, y_, lab).double()
                zu = -(z2 - ground.fine(x2, y2, ground.label(x2, y2)).double() - z) / d_step
                zr, ar = -P_._along(z, de), P_._along(a, de)
                zy = zr - zu * ar
                r = torch.sqrt(yy3 * yy3 + z * z + a * a)
                stretch = torch.sqrt(1.0 + zy * zy + zu * zu)
                cosi = ((z + yy3 * zy + a * zu) / r / stretch).clamp(0.0, 1.0)
                look = torch.atan2(yy3.expand_as(z), z)
                visible = (look >= torch.cummax(look, dim=2).values - 1e-9) & (z > 0)
                down_deg = torch.rad2deg(torch.atan2(z * ct3 + a * st3, yy3.expand_as(z)) - sg * ro3)
                if not wide:
                    pattern = session.pat_far_t[None, :, None]
                    width = 2.0 / rays * P_.ray_width(u3, r * session.sin_theta, st3, ct3, a, z, r, rise, session.sin_theta)
                else:
                    log_r = torch.log(r).contiguous()
                    v_idx = (torch.searchsorted(nodes_t, log_r) - 1).clamp(0, len(nodes_t) - 2)
                    t_frac = ((log_r - nodes_t[v_idx]) / (nodes_t[v_idx + 1] - nodes_t[v_idx])).clamp(0.0, 1.0)
                    span = r * session.sin_theta + session.margin
                    if one is None:
                        q_idx = torch.arange(rays, device=dev)[None, :, None]
                        pattern = table[v_idx, q_idx] * (1.0 - t_frac) + table[v_idx + 1, q_idx] * t_frac
                    else:
                        o_sh = shift[:, None, :] / (2.0 * span)
                        pattern = ss_mod.physics._look_up(one, v_idx, t_frac, u3 + o_sh) * ss_mod.physics._look_up(one, v_idx, t_frac, u3 - o_sh)
                    width = 2.0 / rays * P_.ray_width(u3, span, st3, ct3, a, z, r, rise, session.sin_theta)
                loss = -40.0 * torch.log10(r) - (2.0 * session.alpha) * r + ins.beam.vertical_db(down_deg)
                level = ground.mean_power(x_, y_, lab, num.sub, width, de, sh3, ch3, sg, vectorized=vectorize_sub)
                e = (level * (cosi ** scene.scattering.exponent) * stretch * de * width * pattern * torch.pow(10.0, loss / 10.0) * visible)
                first_t = torch.where(visible, r, torch.full_like(r, float("inf"))).amin(dim=(1, 2))
                e_flat = e.reshape(m, -1)
                shares = ss_mod.physics.patch_shares((r / de).reshape(m, -1), ((yy3 - z * zr + a * ar).abs() / r).reshape(m, -1),
                                                     (visible | (z > 0) if soft_labels else visible).reshape(m, -1))
                if need_gt:
                    lab_flat, vis_flat = lab.reshape(m, -1), visible.reshape(m, -1)
                if need_xy:
                    dx_flat, dy_flat = (x_ - px0[:, None, :]).reshape(m, -1), (y_ - py0[:, None, :]).reshape(m, -1)
                if soft_labels and need_gt:
                    g_base = (stretch * width).float().reshape(m, -1) * (z.reshape(m, -1) > 0)
                    vis_cosi = vis_flat & (cosi.reshape(m, -1) > 0)
                for cell, part in shares:
                    ok = (cell < ne) & (part > 0)
                    e_all.scatter_add_(1, cell.clamp(max=ne - 1), (e_flat * part * ok).float())
                    if need_gt:
                        out_c = cell // sub
                        ok_o = ok & (out_c < ns)
                        out_cl = out_c.clamp(max=ns - 1)
                        ep = e_flat * part * ok_o
                        for ci, cv in enumerate(session.CLASSES):
                            by_class[ci].scatter_add_(1, out_cl, ep * (lab_flat == cv))
                        if need_xy:
                            sx.scatter_add_(1, out_cl, ep * dx_flat)
                            sy.scatter_add_(1, out_cl, ep * dy_flat)
                        seen.scatter_add_(1, out_cl, (vis_flat & ok_o).float())
                        if soft_labels:
                            g_val = g_base * part * ok_o
                            area[0].scatter_add_(1, out_cl, g_val)
                            area[1].scatter_add_(1, out_cl, g_val * vis_cosi)
            else:
                first_t = torch.full((m,), float("inf"), device=dev, dtype=torch.float64)
                for q in range(rays):
                    a, z, x_, y_, left = P_.on_ground(ground.height, (pz - under).expand(m, ne), px, py, pz, yy, sg, sh, ch, st, ct,
                                                      session.u_t[q], session.sin_theta, session.margin)
                    lost += left.sum()
                    lab = ground.label(x_, y_)
                    d_step = 0.1
                    x2, y2 = x_ + d_step * sh, y_ + d_step * ch
                    z2 = pz - ground.height(x2, y2).double()
                    rise = -(z2 - z) / d_step
                    z = z - ground.fine(x_, y_, lab).double()
                    zu = -(z2 - ground.fine(x2, y2, ground.label(x2, y2)).double() - z) / d_step
                    zr, ar = -P_._along(z, de), P_._along(a, de)
                    zy = zr - zu * ar
                    r = torch.sqrt(yy * yy + z * z + a * a)
                    stretch = torch.sqrt(1.0 + zy * zy + zu * zu)
                    cosi = ((z + yy * zy + a * zu) / r / stretch).clamp(0.0, 1.0)
                    look = torch.atan2(yy.expand_as(z), z)
                    visible = (look >= torch.cummax(look, 1).values - 1e-9) & (z > 0)
                    down_deg = torch.rad2deg(torch.atan2(z * ct + a * st, yy.expand_as(z)) - sg * ro)
                    if not wide:
                        pattern = session.pat_far_t[q]
                        width = 2.0 / rays * P_.ray_width(session.u_t[q], r * session.sin_theta, st, ct, a, z, r, rise, session.sin_theta)
                    else:
                        log_r = torch.log(r).contiguous()
                        v_idx = (torch.searchsorted(nodes_t, log_r) - 1).clamp(0, len(nodes_t) - 2)
                        t_frac = ((log_r - nodes_t[v_idx]) / (nodes_t[v_idx + 1] - nodes_t[v_idx])).clamp(0.0, 1.0)
                        span = r * session.sin_theta + session.margin
                        if one is None:
                            pattern = table[v_idx, q] * (1.0 - t_frac) + table[v_idx + 1, q] * t_frac
                        else:
                            o_sh = shift / (2.0 * span)
                            pattern = ss_mod.physics._look_up(one, v_idx, t_frac, session.u_t[q] + o_sh) * ss_mod.physics._look_up(one, v_idx, t_frac, session.u_t[q] - o_sh)
                        width = 2.0 / rays * P_.ray_width(session.u_t[q], span, st, ct, a, z, r, rise, session.sin_theta)
                    loss = -40.0 * torch.log10(r) - (2.0 * session.alpha) * r + ins.beam.vertical_db(down_deg)
                    level = ground.mean_power(x_, y_, lab, num.sub, width, de, sh, ch, sg, vectorized=vectorize_sub)
                    e = (level * (cosi ** scene.scattering.exponent) * stretch * de * width * pattern * torch.pow(10.0, loss / 10.0) * visible)
                    for cell, part in ss_mod.physics.patch_shares(r / de, (yy - z * zr + a * ar).abs() / r, visible | (z > 0) if soft_labels else visible):
                        ok = (cell < ne) & (part > 0)
                        e_all.scatter_add_(1, cell.clamp(max=ne - 1), (e * part * ok).float())
                        if need_gt:
                            out_c = cell // sub
                            ok_o = ok & (out_c < ns)
                            out_cl = out_c.clamp(max=ns - 1)
                            ep = e * part * ok_o
                            for ci, cv in enumerate(session.CLASSES):
                                by_class[ci].scatter_add_(1, out_cl, ep * (lab == cv))
                            if need_xy:
                                sx.scatter_add_(1, out_cl, ep * (x_ - px0))
                                sy.scatter_add_(1, out_cl, ep * (y_ - py0))
                            seen.scatter_add_(1, out_cl, (visible & ok_o).float())
                            if soft_labels:
                                g_val = (stretch * width).float() * part * ok_o * (z > 0)
                                area[0].scatter_add_(1, out_cl, g_val)
                                area[1].scatter_add_(1, out_cl, g_val * (visible & (cosi > 0)))
                    first_t = torch.minimum(first_t, torch.where(visible, r, torch.full_like(r, float("inf"))).min(1).values)

            if fold:
                before = torch.cat([carry, e_all[:-1]])
                carry = e_all[-1:].clone()
                for j in range(m):
                    if np.isfinite(step[i + j]):
                        o_f = int(round(step[i + j] / de))
                        tail = before[j, o_f : o_f + keep]
                        e_all[j, : len(tail)] += tail

            if do_prof:
                if is_cuda:
                    torch.cuda.synchronize(dev)
                prof["ray_geom_s"] += time.perf_counter() - t_r0

            t_f0 = time.perf_counter() if do_prof else 0.0
            p_chunk = e_all[:, :keep]
            v = torch.sqrt(torch.clamp(p_chunk[:, session.fine_t], min=0.0) * session.share_f).to(session.rdtype)
            total_p = torch.zeros((m, ns), device=dev, dtype=session.rdtype)
            gain_chunk_np = np.zeros((m,), dtype=np.float64)
            if exp.ping_gain_db is not None:
                gain_chunk_np = draw_ping_gain_db(seed, abs_pidx, exp.ping_gain_db[0], exp.ping_gain_db[1], sides=sides)[:, k]
            gain_t = torch.tensor(gain_chunk_np, device=dev, dtype=session.rdtype)[:, None]

            np_cdt = np.complex64 if fft_precision == "complex64" else np.complex128
            for look in range(ins.receiver.looks):
                if external_grain is not None:
                    grain = torch.tensor(external_grain[s, k, look], device=dev, dtype=session.cdtype)
                elif overlap_objs is not None:
                    grain = overlap_objs[k][look].step(centres[s], shift_b_chunk, turn_b_chunk, session.speckle_bins).to(session.cdtype)
                elif gpu_native_rng and is_cuda:
                    grain = draw_on_device(seed, abs_pidx, k, look, ns * session.ov, COMP_SPECKLE, dev, session.rdtype)
                else:
                    g_np = draw_complex_gaussian_pings(seed, abs_pidx, k, look, ns * session.ov, COMP_SPECKLE, dtype=np_cdt)
                    grain = torch.from_numpy(g_np).to(dev)
                x_sig = torch.fft.ifft(torch.fft.fft(v * grain, n=session.m_fft, dim=1) * session.spec_t, dim=1)
                x_sig = torch.roll(x_sig, shifts=-session.lead, dims=1)[:, session.first_idx : session.first_idx + ns * session.ov : session.ov]
                if session.sigma2 > 0.0:
                    if external_noise is not None:
                        qn = torch.tensor(external_noise[s, k, look], device=dev, dtype=session.cdtype)
                    elif gpu_native_rng and is_cuda:
                        qn = draw_on_device(seed, abs_pidx, k, look, ns * session.ov + session.pad, COMP_NOISE, dev, session.rdtype)
                    else:
                        n_np = draw_complex_gaussian_pings(seed, abs_pidx, k, look, ns * session.ov + session.pad, COMP_NOISE, dtype=np_cdt)
                        qn = torch.from_numpy(n_np).to(dev)
                    q_f = torch.fft.ifft(torch.fft.fft(qn, n=session.m_fft, dim=1) * session.noise_spec_t, dim=1)
                    x_sig = x_sig + math.sqrt(session.sigma2) * q_f[:, session.pad : session.pad + ns * session.ov : session.ov]
                total_p = total_p + (x_sig.real * x_sig.real + x_sig.imag * x_sig.imag)
            amp_chunk = torch.sqrt(total_p / ins.receiver.looks) * torch.pow(10.0, (session.tvg_t[None, :] + gain_t) / 20.0)
            if do_prof:
                if is_cuda:
                    torch.cuda.synchronize(dev)
                prof["receive_fft_s"] += time.perf_counter() - t_f0

            t_t0 = time.perf_counter() if do_prof else 0.0
            first_out[s, k] = first_t.cpu().numpy()
            if need_gt:
                tot = by_class.sum(0)
                lit = (seen > 0) & (tot > 0)
                water = ~lit & (session.cells_t[None] < first_t[:, None])
                best = session.classes_t[by_class.argmax(0)]
                lbl_t = torch.where(lit, best, torch.full_like(best, ss_mod.UNKNOWN))
                sh_t = ~lit & ~water

            if need_gpu_out:
                amp_gpu_out[s, k] = amp_chunk
                mean_gpu_out[s, k] = p_chunk.reshape(m, ns, sub).sum(dim=-1)
                label_gpu_out[s, k] = lbl_t
                shadow_gpu_out[s, k] = sh_t
                sum_sq += float(torch.sum(amp_chunk.double() ** 2).item())
                count_sq += amp_chunk.numel()
            else:
                amp_np = amp_chunk.cpu().numpy().astype(np.float64, copy=False)
                amp_out[s, k] = amp_np
                sum_sq += float(np.sum(amp_np * amp_np))
                count_sq += amp_np.size
                mean_out[s, k] = p_chunk.reshape(m, ns, sub).sum(dim=-1).cpu().numpy()
                if capture_power_out is not None:
                    capture_power_out[s, k] = p_chunk.cpu().numpy()
                if need_gt:
                    label_out[s, k] = lbl_t.cpu().numpy()
                    shadow_out[s, k] = sh_t.cpu().numpy()
                    if soft_labels:
                        share_out[s, k] = torch.where(lit, by_class / tot.clamp(min=1e-300), torch.zeros_like(tot)).permute(1, 2, 0).cpu().numpy()
                        sight_out[s, k] = torch.where(area[0] > 0, area[1] / area[0], torch.full_like(tot, float("nan"))).cpu().numpy()
                if need_xy:
                    nan_t = torch.full_like(sx, float("nan"))
                    gx_out[s, k] = torch.where(lit, sx / tot + px0, nan_t).cpu().numpy()
                    gy_out[s, k] = torch.where(lit, sy / tot + py0, nan_t).cpu().numpy()
            if do_prof:
                if is_cuda:
                    torch.cuda.synchronize(dev)
                prof["transfer_s"] += time.perf_counter() - t_t0

        carry_out_map[k] = carry

    if stream_state is not None:
        stream_state["carry"] = carry_out_map
        stream_state["prev_t"] = float(track.t[-1])
        stream_state["cum_along_m"] = float(along[-1])
        stream_state["prev_pose"] = {
            "t": float(track.t[-1]), "x": float(track.x[-1]), "y": float(track.y[-1]), "z": float(track.z[-1]),
            "heading": float(track.heading[-1]), "pitch": float(track.pitch[-1]), "roll": float(track.roll[-1]),
        }
        stream_state["prev_pose_is_synthetic"] = False

    t_s0 = time.perf_counter() if do_prof else 0.0
    scale = (math.sqrt(sum_sq / max(count_sq, 1)) or 1.0) if normalize else session.fixed_scale

    P_.warn_lost(int(lost), n * n_sides * rays * ne)
    meta = dict(
        sonar_pose=poses,
        instrument=ins.name, lever_m=tuple(ins.lever_m), assumptions=ins.assumptions, experimental=exp.used(),
        sound_speed=session.c, sample_m=session.dr, frequency_khz=session.f / 1e3,
        seed=seed, normalized=bool(normalize), scale=float(scale),
        noise_power=session.sigma2, signal_samples=session.ov, tvg_db=session.tvg_t.cpu().numpy(), clean_power=None,     # noise-free power: reference engine only
        numerics=(num.rays, num.sub), backend=f"fast_{dev.type}",
        fft_precision=fft_precision, chunk_pings=chunk, output_mode=output_mode,
    )

    if need_gpu_out:
        amp_gpu_out = amp_gpu_out / scale
        out_dict = {
            "amplitude": amp_gpu_out,
            "expected_power": mean_gpu_out,
            "label": label_gpu_out,
            "shadow": shadow_gpu_out,
            "first_return": first_out,
            "altitude": alt_out,
            "slant_range": session.r_np,
            "meta": meta,
        }
        if do_prof:
            if is_cuda:
                torch.cuda.synchronize(dev)
            prof["store_image_s"] = time.perf_counter() - t_s0
            prof["total_s"] = time.perf_counter() - t0_all
            prof["gpu_mem"] = query_torch_cuda_memory(dev) if is_cuda else None
            return out_dict, prof
        return out_dict

    if gx_out is not None:
        ss_mod.physics.warn_outside(scene.world, gx_out, gy_out)
    if mdir is not None:
        # one integer scale for the whole line, also when it was written in parts
        is_uint = (getattr(ins.recording, "number_format", "float") == "uint")
        global_mid = _compute_global_positive_median(amp_out, scale, chunk) if (is_uint and normalize) else None
        probe = safe_store_recording(ins.recording, np.ones((1, 1, 1), dtype=np.float64), fixed=not normalize, global_uint_middle=global_mid)
        stored = np.memmap(mdir / "amplitude.dat", dtype=probe.dtype, mode="w+", shape=(n, n_sides, ns))
        for i in range(0, n, chunk):
            s = slice(i, min(i + chunk, n))
            scaled_c = np.asarray(amp_out[s], dtype=np.float64) / scale
            stored[s] = safe_store_recording(ins.recording, scaled_c, fixed=not normalize, global_uint_middle=global_mid)
        stored.flush(); mean_out.flush(); label_out.flush(); shadow_out.flush()
        gx_out.flush(); gy_out.flush(); first_out.flush(); alt_out.flush()
        if soft_labels:
            share_out.flush(); sight_out.flush()
        del amp_out
    else:
        amp_out /= scale
        stored = safe_store_recording(ins.recording, amp_out, fixed=not normalize)

    parts = dict(
        label=label_out if label_out is not None else np.empty((0,), dtype=np.uint8),
        shadow=shadow_out if shadow_out is not None else np.empty((0,), dtype=bool),
        x=gx_out if gx_out is not None else np.empty((0,), dtype=np.float64),
        y=gy_out if gy_out is not None else np.empty((0,), dtype=np.float64),
        first_return=first_out, altitude=alt_out, class_share=share_out, visible_share=sight_out,
    )
    img = ss_mod.Image(stored, slant_range=session.r_np, expected_power=mean_out, meta=meta, **parts)

    if do_prof:
        if is_cuda:
            torch.cuda.synchronize(dev)
        prof["store_image_s"] = time.perf_counter() - t_s0
        prof["total_s"] = time.perf_counter() - t0_all
        prof["chunk_pings"] = chunk
        prof["batch_rays"] = batch_rays
        prof["gpu_mem"] = query_torch_cuda_memory(dev) if is_cuda else None
        return img, prof
    return img
