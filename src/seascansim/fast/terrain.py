"""Ground kept on the device for a whole line, so that the maps are sent to the graphics card once.

Heights come from the code of the reference engine. Rock roughness is measured on the map before smoothing.
"""
from __future__ import annotations

import math

import numpy as np
import torch


class PersistentTerrain:
    """Device-resident static scene cache created once per scene."""

    def __init__(
        self,
        scene,
        terrain_seed: int,
        dev: torch.device,
        f_khz: float,
        ss_mod,
        rock_fine=None,
    ):
        self.s = scene
        self.dev = dev
        self.ss = ss_mod
        sb = scene.seabed
        self.CLASSES = (ss_mod.SEDIMENT, ss_mod.MIXED, ss_mod.ROCK, ss_mod.MUD, ss_mod.UNKNOWN)

        rock_present = bool(np.isin(scene.world.classes, (ss_mod.ROCK, ss_mod.MIXED)).any())
        has_rough = sb.sediment_slope_deg > 0 or sb.ripple_wavelength_m > 0 or rock_present
        self.reference = ss_mod.physics._Ground(scene, terrain_seed, dev, f_khz, rock_fine)
        self.rock_fine = rock_fine
        self.relief = self.reference.relief
        assert (self.relief is not None) == has_rough
        world = self.reference.world                              # smoothed map with the objects on it
        self.world = world

        self.depth_t = torch.as_tensor(world.depth, dtype=torch.float32, device=dev).contiguous()
        self.classes_t = torch.as_tensor(world.classes, dtype=torch.uint8, device=dev).contiguous()
        self.H, self.W = self.depth_t.shape
        self.cell_m = float(world.cell_m)
        self.inv_cell = 1.0 / self.cell_m
        self.x0 = float(world.x0)
        self.y1 = float(world.y1)

        # roughness of the map before smoothing, as in the reference engine
        self.rough_t = None
        if self.relief is not None and sb.rock_strength_from_depth and scene.world.cell_m <= 1.5:
            self.rough_t = scene.world.rock_roughness().to(dev).contiguous()

        lift = 10.0 * math.log10(min(max(f_khz, 100.0), 445.0) / 445.0)
        level = np.full(256, np.nan)
        for c_id, v in scene.scattering.level_db:
            level[c_id] = v
        for c_id, v in zip((ss_mod.SEDIMENT, ss_mod.MIXED, ss_mod.ROCK, ss_mod.MUD), sb.frequency_slope):
            level[c_id] += lift * v
        if np.isnan(level[list(self.CLASSES)]).any():
            raise ValueError("scattering levels are needed for every class")
        self.power_t = torch.tensor(10.0 ** (np.nan_to_num(level) / 10.0), device=dev, dtype=torch.float32)
        self.border_t = None
        self._sub_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    def mark_borders(self, reach_m: float):
        k = int(math.ceil(reach_m / self.cell_m)) * 2 + 1
        a = torch.nn.functional.pad(self.classes_t.float()[None, None], (1, 1, 1, 1), value=-1.0)
        p_max = torch.nn.functional.max_pool2d(a, k, 1, k // 2)
        p_min = -torch.nn.functional.max_pool2d(-a, k, 1, k // 2)
        self.border_t = (p_max != p_min)[0, 0]

    def height(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        c = (x - self.x0) * self.inv_cell - 0.5
        r = (self.y1 - y) * self.inv_cell - 0.5
        i = torch.floor(r).long().clamp(0, self.H - 2)
        j = torch.floor(c).long().clamp(0, self.W - 2)
        u = (r - i).clamp(0.0, 1.0).float()
        t = (c - j).clamp(0.0, 1.0).float()
        z = self.depth_t
        return (z[i, j] * (1.0 - t) + z[i, j + 1] * t) * (1.0 - u) + (z[i + 1, j] * (1.0 - t) + z[i + 1, j + 1] * t) * u

    def label(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        r = torch.floor((self.y1 - y) * self.inv_cell).long()
        c = torch.floor((x - self.x0) * self.inv_cell).long()
        ok = (r >= 0) & (c >= 0) & (r < self.H) & (c < self.W)
        lab = self.classes_t[r.clamp(0, self.H - 1), c.clamp(0, self.W - 1)]
        return torch.where(ok, lab, torch.full_like(lab, self.ss.UNKNOWN))

    def nearest_rough(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        r = torch.floor((self.y1 - y) * self.inv_cell).long().clamp(0, self.H - 1)
        c = torch.floor((x - self.x0) * self.inv_cell).long().clamp(0, self.W - 1)
        return self.rough_t[r, c]

    def fine(self, x: torch.Tensor, y: torch.Tensor, lab: torch.Tensor) -> torch.Tensor:
        """Height of the fine relief: the reference engine's own code, so a new seabed option can never be ignored here."""
        if self.relief is None:
            return torch.zeros_like(x, dtype=torch.float32)
        return self.reference.fine(x, y, lab)

    def mean_power(self, x, y, lab, sub: int, along, across: float, sh, ch, sg: int, vectorized: bool = True) -> torch.Tensor:
        out = self.power_t[lab.long()]
        if sub == 1 or self.border_t is None:
            return out
        i = (torch.floor((self.y1 - y) * self.inv_cell).long() + 1).clamp(0, self.border_t.shape[0] - 1)
        j = (torch.floor((x - self.x0) * self.inv_cell).long() + 1).clamp(0, self.border_t.shape[1] - 1)
        near = self.border_t[i, j].nonzero(as_tuple=True)
        n_near = len(near[0])
        if n_near == 0:
            return out

        def pick(v):
            return v.expand_as(x)[near] if torch.is_tensor(v) else v

        x0 = x[near]
        y0 = y[near]
        s_ = pick(sh)
        c_ = pick(ch)
        al = pick(along)

        if vectorized:
            if sub not in self._sub_cache:
                o = (torch.arange(sub, device=self.dev, dtype=torch.float64) + 0.5) / sub - 0.5
                oa, ob = torch.meshgrid(o, o, indexing="ij")
                self._sub_cache[sub] = (oa.reshape(1, -1), ob.reshape(1, -1))
            oa, ob = self._sub_cache[sub]
            # Chunk n_near if huge to bound peak temporary memory on small graphics cards
            chunk_k = 32768
            p_mean = torch.empty(n_near, device=self.dev, dtype=torch.float32)
            for k0 in range(0, n_near, chunk_k):
                k1 = min(k0 + chunk_k, n_near)
                xk = x0[k0:k1, None]
                yk = y0[k0:k1, None]
                sk = s_[k0:k1, None] if torch.is_tensor(s_) else s_
                ck = c_[k0:k1, None] if torch.is_tensor(c_) else c_
                ak = al[k0:k1, None] if torch.is_tensor(al) else al
                da = ak * oa
                db = (across * sg) * ob
                labs = self.label(xk + da * sk + db * ck, yk + da * ck - db * sk).long()
                p_mean[k0:k1] = self.power_t[labs].mean(dim=1)
        else:
            p = torch.zeros(n_near, device=self.dev, dtype=torch.float32)
            o_list = ((np.arange(sub) + 0.5) / sub - 0.5).tolist()
            for a in o_list:
                for b in o_list:
                    da, db = al * a, across * b * sg
                    p += self.power_t[self.label(x0 + da * s_ + db * c_, y0 + da * c_ - db * s_).long()]
            p_mean = p / (sub ** 2)

        out = out.clone()
        out[near] = p_mean
        return out
