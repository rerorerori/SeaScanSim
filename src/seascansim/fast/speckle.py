"""Shared speckle of overlapping pings on the device: same kernel and same grid of scatterers as aperture.Speckle.
"""
from __future__ import annotations

import copy
import math
from typing import Optional

import numpy as np
import torch


class AcceleratedOverlapSpeckle:
    """Speckle shared between pings, see aperture.Speckle."""

    def __init__(
        self,
        ss_mod,
        edges: np.ndarray,
        wavelength: float,
        length: float,
        taper: str,
        seed,
        device: str = "cpu",
        position: Optional[np.ndarray] = None,
        shift: Optional[np.ndarray] = None,
        turn: Optional[np.ndarray] = None,
        step: Optional[float] = None,
    ):
        self.ss = ss_mod
        self.dev = torch.device(device)
        self.edges = np.asarray(edges, dtype=np.float64)
        self.wavelength = float(wavelength)
        self.k = 4.0 * math.pi / self.wavelength
        self.length = float(length)
        self.taper = str(taper)
        self.STEP = step or ss_mod.aperture.Speckle.step_for(
            self.length, self.wavelength, 0.0 if turn is None else float(np.ptp(turn, axis=0).max()))
        self.seed = seed
        self.j = np.arange(-int(self.length / 2.0 / self.STEP) - 1, int(self.length / 2.0 / self.STEP) + 2)
        self.K_len = len(self.j)
        self.mid = np.sqrt(np.maximum(self.edges[:-1], 0.3) * self.edges[1:])

        # Persistent streaming state
        self._rng = np.random.default_rng(self.seed)
        self._lo: Optional[int] = None
        self._rows: Optional[torch.Tensor] = None
        self._last_x: Optional[np.ndarray] = None

        # On-demand quantized kernel cache: (bin_idx, round(shift/0.01)) -> (mg, w)
        self._kernel_cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}

        # Optional batch fields (when initialized for full-line batch draw)
        self.x = np.asarray(position, dtype=np.float64) if position is not None else None
        self.shift = np.asarray(shift, dtype=np.float64) if shift is not None else None
        self.turn = np.asarray(turn, dtype=np.float64) if turn is not None else None
        self._batch_grid = None
        if self.shift is not None:
            self._batch_grid = []
            for b, r in enumerate(self.mid):
                lo_s, hi_s = float(self.shift[:, b].min()), float(self.shift[:, b].max())
                s_grid = np.linspace(lo_s, hi_s, max(1, min(81, int(math.ceil((hi_s - lo_s) / 0.01)) + 1)))
                self._batch_grid.append((s_grid, [self.ss.aperture.kernel(r, v, self.wavelength, self.length, self.taper) for v in s_grid]))

    def _get_kernel(self, b: int, shift_val: float) -> tuple[np.ndarray, np.ndarray]:
        q_key = (b, int(round(shift_val / 0.01)))
        if q_key not in self._kernel_cache:
            v_q = q_key[1] * 0.01
            self._kernel_cache[q_key] = self.ss.aperture.kernel(self.mid[b], v_q, self.wavelength, self.length, self.taper)
        return self._kernel_cache[q_key]

    @torch.inference_mode()
    def step(
        self,
        along_chunk: np.ndarray,
        shift_chunk: np.ndarray,
        turn_chunk: np.ndarray,
        cells: np.ndarray,
        use_batch_grid: bool = False,
    ) -> torch.Tensor:
        """
        Advance persistent scatterer grid by a chunk of pings (m_c >= 1).
        Guarantees exact continuity across arbitrary chunk sizes & checkpoint/resume!
        """
        x_c = np.asarray(along_chunk, dtype=np.float64)           # pings, or pings x range bins
        if x_c.ndim == 1:
            x_c = x_c[:, None] + np.zeros(len(self.mid))
        sh_c = np.asarray(shift_chunk, dtype=np.float64)
        tu_c = np.asarray(turn_chunk, dtype=np.float64)
        m_c = len(x_c)
        if m_c > 1 and not np.all(np.diff(x_c, axis=0) >= -1e-9):
            raise ValueError("pings must advance along the track")
        if self._last_x is not None and (x_c[0] < self._last_x - 1e-9).any():
            raise ValueError("streaming pings must advance monotonically along the track")
        self._last_x = x_c[-1].copy()

        origin = np.round(x_c / self.STEP).astype(int)
        n_cells = len(cells)
        need0 = int(origin.min() + self.j[0])
        need1 = int(origin.max() + self.j[-1] + 1)

        if self._rows is None or self._lo is None:
            self._lo = need0
            self._rows = torch.zeros((0, n_cells), dtype=torch.complex64, device=self.dev)
        if need0 > self._lo:
            curr_end = self._lo + self._rows.shape[0]
            if need0 > curr_end:
                # Jump larger than antenna length: advance RNG over skipped scatterer rows so that the result does not depend on the batch
                gap = need0 - curr_end
                _ = self._rng.standard_normal((gap, n_cells, 2), dtype=np.float32)
                self._rows = torch.zeros((0, n_cells), dtype=torch.complex64, device=self.dev)
            else:
                self._rows = self._rows[need0 - self._lo :]
            self._lo = need0
        extra = need1 - (self._lo + self._rows.shape[0])
        if extra > 0:
            g = self._rng.standard_normal((extra, n_cells, 2), dtype=np.float32) / np.float32(2 ** 0.5)
            new_r = torch.from_numpy(g[..., 0] + 1j * g[..., 1]).to(self.dev)
            self._rows = torch.cat([self._rows, new_r], dim=0)

        starts = np.searchsorted(cells, np.arange(len(self.edges)))
        out = torch.empty((m_c, n_cells), dtype=torch.complex64, device=self.dev)

        for b in range(len(self.mid)):
            c0, c1 = int(starts[b]), int(starts[b + 1])
            if c0 == c1:
                continue
            m_pos = self.j[None, :] * self.STEP + (origin[:, b] * self.STEP - x_c[:, b])[:, None]
            a_off = origin[:, b] + int(self.j[0]) - self._lo
            idx_rows = torch.tensor(a_off[:, None] + np.arange(self.K_len)[None, :], dtype=torch.long, device=self.dev)
            K_mat = np.empty((m_c, self.K_len), dtype=np.complex64)
            if use_batch_grid and self._batch_grid is not None:
                grid, tab = self._batch_grid[b]
                near = np.abs(sh_c[:, b][:, None] - grid[None, :]).argmin(axis=1)
                for q in range(m_c):
                    mg, w = tab[near[q]]
                    kq = np.interp(m_pos[q], mg, w.real, 0.0, 0.0) + 1j * np.interp(m_pos[q], mg, w.imag, 0.0, 0.0)
                    kq = kq * np.exp(1j * self.k * tu_c[q, b] * m_pos[q])
                    nrm = float(np.sqrt((np.abs(kq) ** 2).sum()))
                    K_mat[q] = (kq / nrm).astype(np.complex64)
            else:
                for q in range(m_c):
                    mg, w = self._get_kernel(b, float(sh_c[q, b]))
                    kq = np.interp(m_pos[q], mg, w.real, 0.0, 0.0) + 1j * np.interp(m_pos[q], mg, w.imag, 0.0, 0.0)
                    kq = kq * np.exp(1j * self.k * tu_c[q, b] * m_pos[q])
                    nrm = float(np.sqrt((np.abs(kq) ** 2).sum()))
                    K_mat[q] = (kq / nrm).astype(np.complex64)
            K_t = torch.from_numpy(K_mat).to(self.dev)
            gathered = self._rows[idx_rows, c0:c1]
            out[:, c0:c1] = torch.einsum("qk,qkc->qc", K_t, gathered)
        return out

    @torch.inference_mode()
    def draw(self, cells: np.ndarray, chunk: int = 64):
        """Batch generator compatible with aperture.Speckle.draw()."""
        assert self.x is not None and self.shift is not None and self.turn is not None
        self.reset()
        for i in range(0, len(self.x), chunk):
            s = slice(i, min(i + chunk, len(self.x)))
            out = self.step(self.x[s], self.shift[s], self.turn[s], cells, use_batch_grid=True)
            yield s, out

    def reset(self):
        self._rng = np.random.default_rng(self.seed)
        self._lo = None
        self._rows = None
        self._last_x = None

    def state_dict(self) -> dict:
        return {
            "lo": self._lo,
            "rows": None if self._rows is None else self._rows.detach().cpu().numpy().copy(),
            "last_x": self._last_x,
            "rng_state": copy.deepcopy(self._rng.bit_generator.state),
        }

    def load_state_dict(self, state: dict):
        self._lo = state["lo"]
        self._rows = None if state["rows"] is None else torch.from_numpy(state["rows"].copy()).to(self.dev)
        self._last_x = state["last_x"]
        self._rng = np.random.default_rng(self.seed)
        self._rng.bit_generator.state = copy.deepcopy(state["rng_state"])
