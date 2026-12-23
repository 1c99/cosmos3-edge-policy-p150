"""One DROID request on the p150: the und prefill of both CFG branches, then 4 steps x 2 branches of the gen pass,
with the host loop of host/sampler.py around them.

Both CFG branches of a step read the same gen tokens, so they are projected and uploaded once per step. Traced mode
keeps every per-request device input in a persistent buffer (prompt embeddings, rope tables, the gen mask, the und
K/V caches, one gen-token buffer shared by the branches) and captures four traces at start-up: the und prefill and
the gen pass of each branch. A request then only writes those buffers from the host, replays traces and reads the
gen hidden back, so no device buffer is allocated between a capture and its replays. The cond prompt is padded to
256 rows (the request is refused above that), the empty uncond prompt to 128.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import torch

from tt_cosmos3_policy.arch import ARCH
from tt_cosmos3_policy.host import sampler
from tt_cosmos3_policy.host.embed import GenIO, Weights, rope_tables
from tt_cosmos3_policy.host.request import Branch, PolicyRequest
from tt_cosmos3_policy.tt.model import GEN_ROWS, BranchState, TtCosmos3, gen_tokens

BRANCH_ROWS = {"cond": 256, "uncond": 128}
TRACE_REGION = 200 * 1024 * 1024


@dataclass
class Timing:
    ms: dict = field(default_factory=dict)

    def add(self, key: str, t0: float) -> None:
        self.ms[key] = self.ms.get(key, 0.0) + 1e3 * (time.perf_counter() - t0)


class DevicePolicy:
    def __init__(self, device, w: Weights, profile: str = "accurate", cache_dir=None, traced: bool = False,
                 layers: int = ARCH.layers):
        self.device, self.traced = device, traced
        self.model = TtCosmos3(device, w, profile, layers=layers, cache_dir=cache_dir)
        self.io = GenIO(w)
        self.traces: dict[str, dict] = {}
        if traced:
            self._capture()

    # ------------------------------------------------------------------ host inputs of one branch
    def _und_host(self, br: Branch, rows: int):
        m = self.model
        if br.und_len > rows:
            raise ValueError(f"prompt is {br.und_len} tokens; the traced cond branch holds {rows}")
        emb = torch.nn.functional.pad(m.embed[torch.tensor(br.ids)].float(), (0, 0, 0, rows - br.und_len))
        cos, sin = rope_tables(br.positions[:, : br.und_len])
        pad = (0, 0, 0, rows - br.und_len)
        cos, sin = torch.nn.functional.pad(cos, pad), torch.nn.functional.pad(sin, pad)
        return emb[None, None], cos[None, None], sin[None, None]

    def _gen_host(self, br: Branch, rows: int):
        g = gen_tokens()
        gpos = torch.nn.functional.pad(br.positions[:, br.und_len:], (0, GEN_ROWS - g))
        cos, sin = rope_tables(gpos)
        return cos[None, None], sin[None, None], self.model.gen_mask(br.und_len, rows)

    # ------------------------------------------------------------------ eager
    def _eager_velocity(self, req: PolicyRequest, timing: Timing, io: GenIO):
        m = self.model
        branches = {"cond": req.cond, "uncond": req.uncond}
        t0 = time.perf_counter()
        states = {name: m.prefill(br) for name, br in branches.items()}
        m.ttnn.synchronize_device(self.device)
        timing.add("prefill", t0)
        self.last_kv = (states["cond"].k, states["cond"].v, req.cond.und_len)

        step_x = {}

        def velocity(name, step, t, latents, actions):
            t0 = time.perf_counter()
            if step not in step_x:
                step_x.clear()
                step_x[step] = m.tokens_in(io.tokens(latents, actions, t))
            x = step_x[step]
            timing.add("host_in", t0)
            t0 = time.perf_counter()
            y = m.gen_pass(x, states[name])
            hidden = m.hidden_out(y)
            timing.add("gen_pass", t0)
            t0 = time.perf_counter()
            out = io.outputs(hidden)
            timing.add("host_out", t0)
            return out

        return velocity

    # ------------------------------------------------------------------ traced
    def _buffer(self, shape, dtype):
        ttnn = self.model.ttnn
        return ttnn.from_torch(torch.zeros(shape), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=self.device)

    def _capture(self) -> None:
        """Every persistent buffer of both branches is allocated before the first capture: a buffer allocated after
        a capture can land on that trace's scratch memory, which a replay overwrites."""
        m, ttnn = self.model, self.model.ttnn
        a = ARCH
        bufs, states = {}, {}
        for name, rows in BRANCH_ROWS.items():
            bufs[name] = {"emb": self._buffer((1, 1, rows, a.hidden), m.res_dtype),
                          "und_cos": self._buffer((1, 1, rows, a.head_dim), m.rope_dtype),
                          "und_sin": self._buffer((1, 1, rows, a.head_dim), m.rope_dtype),
                          "x": self._buffer((1, 1, GEN_ROWS, a.hidden), m.res_dtype),
                          "cos": self._buffer((1, 1, GEN_ROWS, a.head_dim), m.rope_dtype),
                          "sin": self._buffer((1, 1, GEN_ROWS, a.head_dim), m.rope_dtype),
                          "mask": self._buffer((1, 1, GEN_ROWS, rows + GEN_ROWS), ttnn.bfloat16),
                          "k": [self._buffer((1, a.kv_heads, rows, a.head_dim), ttnn.bfloat16) for _ in range(m.n)],
                          "v": [self._buffer((1, a.kv_heads, rows, a.head_dim), ttnn.bfloat16) for _ in range(m.n)]}
            b = bufs[name]
            states[name] = BranchState(0, rows, b["k"], b["v"], b["cos"], b["sin"], b["mask"])
        # both branches of a step see the same gen tokens: one shared input buffer, written once per step
        bufs["uncond"]["x"] = bufs["cond"]["x"]
        for name in BRANCH_ROWS:
            self._prefill_into(bufs[name])
            m.gen_pass(bufs[name]["x"], states[name])
        ttnn.synchronize_device(self.device)
        for name, rows in BRANCH_ROWS.items():
            pid = ttnn.begin_trace_capture(self.device, cq_id=0)
            self._prefill_into(bufs[name])
            ttnn.end_trace_capture(self.device, pid, cq_id=0)
            gid = ttnn.begin_trace_capture(self.device, cq_id=0)
            out = m.gen_pass(bufs[name]["x"], states[name])
            ttnn.end_trace_capture(self.device, gid, cq_id=0)
            self.traces[name] = {"buf": bufs[name], "prefill": pid, "gen": gid, "out": out, "rows": rows}

    def _prefill_into(self, buf: dict) -> None:
        ks, vs = self.model.und_stack(buf["emb"], buf["und_cos"], buf["und_sin"])
        for i in range(self.model.n):
            self.model.ttnn.copy(ks[i], buf["k"][i])
            self.model.ttnn.copy(vs[i], buf["v"][i])

    def _write(self, host: torch.Tensor, dev) -> None:
        ttnn = self.model.ttnn
        t = ttnn.from_torch(host.to(torch.float32 if dev.dtype == ttnn.float32 else torch.bfloat16), dtype=dev.dtype,
                            layout=ttnn.TILE_LAYOUT)
        ttnn.copy_host_to_device_tensor(t, dev, cq_id=0)

    def _traced_velocity(self, req: PolicyRequest, timing: Timing, io: GenIO):
        m, ttnn = self.model, self.model.ttnn
        branches = {"cond": req.cond, "uncond": req.uncond}
        t0 = time.perf_counter()
        for name, br in branches.items():
            tr = self.traces[name]
            emb, ucos, usin = self._und_host(br, tr["rows"])
            gcos, gsin, mask = self._gen_host(br, tr["rows"])
            for host, key in ((emb, "emb"), (ucos, "und_cos"), (usin, "und_sin"), (gcos, "cos"), (gsin, "sin"),
                              (mask, "mask")):
                self._write(host, tr["buf"][key])
            ttnn.execute_trace(self.device, tr["prefill"], cq_id=0, blocking=False)
        ttnn.synchronize_device(self.device)
        timing.add("prefill", t0)
        buf = self.traces["cond"]["buf"]
        self.last_kv = (buf["k"], buf["v"], req.cond.und_len)

        written = []

        def velocity(name, step, t, latents, actions):
            tr = self.traces[name]
            t0 = time.perf_counter()
            if written != [step]:
                tokens = torch.nn.functional.pad(io.tokens(latents, actions, t), (0, 0, 0, GEN_ROWS - gen_tokens()))
                self._write(tokens[None, None], tr["buf"]["x"])
                written[:] = [step]
            timing.add("host_in", t0)
            t0 = time.perf_counter()
            ttnn.execute_trace(self.device, tr["gen"], cq_id=0, blocking=False)
            hidden = m.hidden_out(tr["out"])
            timing.add("gen_pass", t0)
            t0 = time.perf_counter()
            out = io.outputs(hidden)
            timing.add("host_out", t0)
            return out

        return velocity

    def und_taps(self, layers=(0, 13, 27)) -> dict:
        """The cond branch's gen-facing und keys and values of the last request, [L, 16, 128] per tapped layer."""
        ks, vs, n = self.last_kv
        out = {}
        for i in layers:
            if i >= len(ks):
                continue
            k = self.model.ttnn.to_torch(ks[i]).float()[0, :, :n].transpose(0, 1)
            v = self.model.ttnn.to_torch(vs[i]).float()[0, :, :n].transpose(0, 1)
            out[f"und_kv_l{i}"] = torch.cat([k, v], dim=1)
        return out

    # ------------------------------------------------------------------ request
    def __call__(self, req: PolicyRequest, x0_frame: torch.Tensor, taps: bool = False,
                 io: GenIO | None = None) -> sampler.Rollout:
        timing = Timing()
        velocity = (self._traced_velocity if self.traced else self._eager_velocity)(req, timing, io or self.io)
        recorded = {}
        t0 = time.perf_counter()
        out = sampler.denoise(req, x0_frame, velocity,
                              tap=(lambda k, v: recorded.__setitem__(k, v.clone())) if taps else None)
        timing.add("denoise_total", t0)
        if taps:
            recorded.update(self.und_taps())
        out.taps = {**recorded, "timing_ms": timing.ms}
        return out

    def close(self) -> None:
        ttnn = self.model.ttnn
        for tr in self.traces.values():
            ttnn.release_trace(self.device, tr["prefill"])
            ttnn.release_trace(self.device, tr["gen"])
        self.traces = {}
