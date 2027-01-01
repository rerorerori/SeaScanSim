"""Number of pings per batch that fits in the memory of the graphics card."""
from __future__ import annotations

import math
from typing import Optional

import torch

MIB = 1024 ** 2


def estimate_vram_breakdown_mib(
    chunk_pings: int,
    n_rays: int,
    n_energy_cells: int,
    world_shape: tuple[int, int],
    n_samples: int,
    n_total_pings: int = 128,
    n_sides: int = 2,
    ov: int = 4,
    pad: int = 64,
    batch_rays: bool = True,
    soft_labels: bool = False,
    has_relief: bool = True,
    near_field_or_inping: bool = False,
    fft_precision: str = "complex64",
) -> dict:
    H, W = world_shape
    persistent_terrain_mib = (H * W * (4 + 1 + 1 + 4)) / MIB
    subgrid_relief_mib = 32.0 if has_relief else 0.0
    r_mult = n_rays if batch_rays else 1
    geom_bytes = chunk_pings * r_mult * n_energy_cells * 8 * 48
    if near_field_or_inping:
        geom_bytes += (400 * 401 * 4) + chunk_pings * r_mult * n_energy_cells * 8 * 16
    geometry_rays_mib = geom_bytes / MIB
    scatter_bytes = chunk_pings * (n_energy_cells * 4 + n_samples * (5 * 4 + 8 + 8 + 4))
    scatter_buffers_mib = scatter_bytes / MIB
    soft_labels_mib = ((chunk_pings * r_mult * n_energy_cells * 8) + chunk_pings * n_samples * 28) / MIB if soft_labels else 0.0
    m_fft = 1 << int(math.ceil(math.log2(max(n_samples * ov + 2 * pad, 1024))))
    c_bytes = 8 if fft_precision == "complex64" else 16
    receiver_mib = (chunk_pings * m_fft * c_bytes * 8) / MIB
    fft_workspace_mib = max(48.0, (chunk_pings * m_fft * c_bytes * 4) / MIB)
    cuda_runtime_base_mib = 300.0

    raw_alloc_mib = (
        cuda_runtime_base_mib + persistent_terrain_mib + subgrid_relief_mib
        + geometry_rays_mib + scatter_buffers_mib + soft_labels_mib
        + receiver_mib + fft_workspace_mib
    )
    est_peak_allocated_mib = round(raw_alloc_mib * 1.25, 2)
    allocator_overhead_mib = round(est_peak_allocated_mib * 0.25, 2)
    est_peak_reserved_mib = round(est_peak_allocated_mib + allocator_overhead_mib, 2)
    per_ping_host_b = n_sides * n_samples * (8 + 4 + 1 + 1 + 8 + 8 + (24 if soft_labels else 0))
    host_output_ram_mib = round((n_total_pings * per_ping_host_b) / MIB, 2)

    return {
        "cuda_runtime_base_mib": round(cuda_runtime_base_mib, 2),
        "persistent_terrain_mib": round(persistent_terrain_mib, 2),
        "subgrid_relief_mib": round(subgrid_relief_mib, 2),
        "geometry_rays_mib": round(geometry_rays_mib, 2),
        "scatter_buffers_mib": round(scatter_buffers_mib, 2),
        "soft_labels_mib": round(soft_labels_mib, 2),
        "receiver_mib": round(receiver_mib, 2),
        "fft_workspace_mib": round(fft_workspace_mib, 2),
        "allocator_overhead_mib": allocator_overhead_mib,
        "est_peak_allocated_mib": est_peak_allocated_mib,
        "est_peak_reserved_mib": est_peak_reserved_mib,
        "host_output_ram_mib": host_output_ram_mib,
    }


def query_torch_cuda_memory(device: torch.device) -> dict:
    if device.type != "cuda" or not torch.cuda.is_available():
        return {"cuda_available": False, "allocated_mib": None, "reserved_mib": None,
                "peak_allocated_mib": None, "peak_reserved_mib": None}
    return {
        "cuda_available": True,
        "allocated_mib": round(torch.cuda.memory_allocated(device) / MIB, 2),
        "reserved_mib": round(torch.cuda.memory_reserved(device) / MIB, 2),
        "peak_allocated_mib": round(torch.cuda.max_memory_allocated(device) / MIB, 2),
        "peak_reserved_mib": round(torch.cuda.max_memory_reserved(device) / MIB, 2),
    }


def select_safe_chunk_pings(
    n_pings: int,
    n_rays: int,
    n_energy_cells: int,
    world_shape: tuple[int, int],
    n_samples: int,
    max_vram_gib: float = 5.5,
    requested: Optional[int] = None,
    batch_rays: bool = True,
    soft_labels: bool = False,
    has_relief: bool = True,
    near_field_or_inping: bool = False,
    raise_on_oom: bool = True,
) -> int:
    limit_mib = max_vram_gib * 1024.0
    cand = min(n_pings, requested if requested is not None else 64)
    while cand >= 1:
        est = estimate_vram_breakdown_mib(
            chunk_pings=cand, n_rays=n_rays, n_energy_cells=n_energy_cells,
            world_shape=world_shape, n_samples=n_samples, batch_rays=batch_rays,
            soft_labels=soft_labels, has_relief=has_relief,
            near_field_or_inping=near_field_or_inping,
        )
        if est["est_peak_reserved_mib"] <= limit_mib:
            return cand
        if cand == 1:
            if raise_on_oom:
                raise MemoryError(
                    f"Even chunk_pings=1 requires est_peak_reserved={est['est_peak_reserved_mib']:.1f} MiB "
                    f"> budget {limit_mib:.1f} MiB ({max_vram_gib} GiB)."
                )
            return 1
        cand = max(1, cand // 2)
    return 1
