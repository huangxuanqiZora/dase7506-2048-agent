"""CUDA n-tuple TD(0) for 2048. Compile with the NVRTC shipped with CUDA PyTorch."""
import ctypes as C
from functools import lru_cache
from pathlib import Path
import os

import numpy as np
import torch


def symmetry_patterns(patterns):
    grid = np.arange(16).reshape(4, 4)
    views = [np.rot90(b, k).ravel() for b in (grid, grid[:, ::-1]) for k in range(4)]
    return np.stack([[v[list(p)] for v in views] for p in patterns])


def feature_source(patterns, radix, stage_level=0):
    lines = [f"#define FEATURE_COUNT {8*len(patterns)}",
             "template<class Visitor> __device__ __forceinline__ void features(Board b, Visitor &op) {"]
    for i in range(16):
        lines.append(f"const int r{i}=min({radix-1}, (int)((b>>{i*4})&15));")
    group_size = radix**len(patterns[0])
    lines.append(f"const int bank = peak(b)>={stage_level} ? {len(patterns)*group_size} : 0;"
                 if stage_level else "const int bank = 0;")
    for group, transforms in enumerate(symmetry_patterns(patterns)):
        for cells in transforms:
            expr = "+".join(f"{radix**j}*r{idx}" for j, idx in enumerate(cells))
            lines.append(f"op.read(bank+{group * group_size}+{expr});")
    return "\n".join(lines+["}"])


@lru_cache(maxsize=16)
def modules(patterns, radix, device, trace_steps=1, trace_decay=0., stage_level=0):
    torch.cuda.set_device(device)
    torch.cuda.init()
    if os.name == "nt":
        root = Path(torch.__file__).parent / "lib"
        nvrtc = C.CDLL(str(next(root.glob("nvrtc64_*_0.dll"))))
        driver = C.WinDLL("nvcuda.dll")
    else:
        from ctypes.util import find_library
        # CUDA wheels on Linux may place NVRTC outside the system linker search path.
        import sysconfig
        wheel_lib = Path(sysconfig.get_path("purelib")) / "nvidia" / "cuda_nvrtc" / "lib"
        library = find_library("nvrtc") or next(iter(sorted(wheel_lib.glob("libnvrtc.so*"))), "libnvrtc.so.12")
        nvrtc = C.CDLL(str(library))
        driver = C.CDLL("libcuda.so.1")
    def check(status):
        if status:
            raise RuntimeError(f"CUDA driver/NVRTC returned {status}")
    prelude = f"#define TRACE_STEPS {trace_steps}\n#define TRACE_DECAY {float(trace_decay)}f\n"
    source = Path(__file__).with_suffix(".cu").read_text().replace("@TUPLES@", prelude+feature_source(patterns, radix, stage_level))
    program = C.c_void_p()
    check(nvrtc.nvrtcCreateProgram(C.byref(program), source.encode(), b"tuple.cu", 0, None, None))
    major, minor = torch.cuda.get_device_capability(device)
    opts = (C.c_char_p*2)(f"--gpu-architecture=compute_{major}{minor}".encode(), b"--std=c++11")
    state = nvrtc.nvrtcCompileProgram(program, len(opts), opts)
    if state:
        size = C.c_size_t()
        nvrtc.nvrtcGetProgramLogSize(program, C.byref(size))
        log = C.create_string_buffer(size.value)
        nvrtc.nvrtcGetProgramLog(program, log)
        nvrtc.nvrtcDestroyProgram(C.byref(program))
        raise RuntimeError(log.value.decode())
    size = C.c_size_t()
    check(nvrtc.nvrtcGetPTXSize(program, C.byref(size)))
    ptx = C.create_string_buffer(size.value)
    check(nvrtc.nvrtcGetPTX(program, ptx))
    check(nvrtc.nvrtcDestroyProgram(C.byref(program)))
    module = C.c_void_p()
    check(driver.cuModuleLoadData(C.byref(module), ptx))
    functions = {}
    for name in ("action_scores", "episodes"):
        handle = C.c_void_p()
        check(driver.cuModuleGetFunction(C.byref(handle), module, name.encode()))
        functions[name] = handle
    def launch(name, n, args):
        params = [C.c_void_p(a.data_ptr()) if torch.is_tensor(a) else
                  C.c_void_p() if a is None else C.c_float(a) if isinstance(a, float) else C.c_int(a)
                  for a in args]
        pointers = (C.c_void_p*len(params))(*[C.addressof(a) for a in params])
        stream = C.c_void_p(torch.cuda.current_stream(device).cuda_stream)
        check(driver.cuLaunchKernel(functions[name], (n+63)//64, 1, 1, 64, 1, 1, 0, stream, pointers, None))
    return launch


def game_tables():
    from src.distill_teacher import left_table
    cells = (np.arange(65536)[:, None] >> np.arange(0, 16, 4)) & 15
    shift = 16 ** np.arange(4)
    moved = left_table().astype(np.int32)
    slides = (moved.clip(max=15) @ shift).astype(np.int32)
    rev = cells[:, ::-1] @ shift
    right = rev[slides[rev]].astype(np.int32)
    # The change in sum(rank * 2**rank) is exactly the immediate merge score.
    gains = ((moved*(1<<moved)).sum(1) - (cells*(1<<cells)).sum(1)).astype(np.int32)
    return np.concatenate([slides, right]), gains


class TupleGPU:
    def __init__(self, patterns, radix=12, base_rows=None, base_scale=.003, optimistic=16000.,
                 goal_bonus=20000., temporal_coherence=False, td_clip=10000.,
                 trace_steps=1, trace_decay=0., stage_level=0):
        self.patterns = tuple(tuple(map(int, p)) for p in patterns)
        self.radix = int(radix)
        self.stage_level = int(stage_level)
        if not 0 <= self.stage_level <= 14:
            raise ValueError("Use stage_level=0 for one bank or a tile rank in [1,14]")
        self.base_scale, self.optimistic, self.goal_bonus = map(float, (base_scale, optimistic, goal_bonus))
        self.temporal_coherence = bool(temporal_coherence)
        self.td_clip = float(td_clip)
        if not self.td_clip > 0:
            raise ValueError("Expected a positive TD error clip")
        if not self.patterns or radix < 2 or radix > 16:
            raise ValueError("Expected nonempty tuples and radix between 2 and 16")
        length = len(self.patterns[0])
        if not length or any(len(p)!=length or len(set(p))!=length or min(p)<0 or max(p)>15 for p in self.patterns):
            raise ValueError("Each tuple must have the same size and distinct board positions")
        n = len(self.patterns)
        rows = np.zeros(65536, np.float32) if base_rows is None else np.asarray(base_rows, dtype=np.float32)
        if rows.shape != (65536,):
            raise ValueError("Expected a 65536-entry base table")
        self.base = torch.tensor(rows, device="cuda")
        self.slides, self.gains = [torch.as_tensor(a,device="cuda") for a in game_tables()]
        self.weights = torch.full((n*(1+bool(stage_level)), radix**length), self.optimistic/(n*8),device="cuda",dtype=torch.float32)
        self.signed = torch.zeros_like(self.weights) if temporal_coherence else None
        self.absolute = torch.zeros_like(self.weights) if temporal_coherence else None
        self.set_trace(trace_steps,trace_decay)

    def set_trace(self, steps, decay):
        """Truncated accumulating eligibility trace with gamma=1 on visited afterstates."""
        if not (int(steps)==steps and 1<=steps<=8 and 0<=decay<=1):
            raise ValueError("Use 1..8 trace steps and decay in [0,1]")
        self.trace_steps, self.trace_decay=int(steps),float(decay)
        self.launch=modules(self.patterns,self.radix,self.weights.device.index,self.trace_steps,self.trace_decay,self.stage_level)

    def enable_stage(self, level):
        """Create an independent late-game bank initialized from the current single-stage values."""
        if self.stage_level or not (int(level)==level and 1<=level<=14):
            raise ValueError("Supply a trained single-stage model and a threshold rank in [1,14]")
        self.stage_level=int(level)
        self.weights=torch.cat((self.weights,self.weights))
        if self.temporal_coherence:
            for name in ("signed","absolute"):
                x=getattr(self,name)
                setattr(self,name,torch.cat((x,torch.zeros_like(x))))
        self.set_trace(self.trace_steps,self.trace_decay)

    def train(self, seeds, cap=2000, alpha=.05, eps=.001):
        seeds = torch.as_tensor(np.asarray(seeds,dtype=np.int64),device="cuda").contiguous()
        n = len(seeds)
        if n==0 or seeds.ndim!=1 or cap<=0 or not (0<alpha<=1 and 0<=eps<=1):
            raise ValueError("Invalid TD training options")
        results = torch.empty((n,3),dtype=torch.int32,device="cuda")
        self.launch("episodes",n,[seeds,n,cap,float(alpha),float(eps),self.slides,self.gains,self.weights,
                                self.base,self.base_scale,self.goal_bonus,self.td_clip,self.signed,self.absolute,results])
        return results.cpu().numpy()

    def scores(self, levels):
        levels = np.asarray(levels)
        if levels.ndim!=3 or levels.shape[1:]!=(4,4) or np.any((levels<0)|(levels>14)):
            raise ValueError("Expected rank boards [B,4,4] in the supported game range")
        packed = np.bitwise_or.reduce(levels.reshape(-1,16).astype(np.uint64) << np.arange(0,64,4,dtype=np.uint64),axis=1)
        board = torch.as_tensor(packed.view(np.int64),device="cuda")
        n = len(board)
        output = torch.empty((n,4),dtype=torch.float32,device="cuda")
        self.launch("action_scores",n,[board,n,self.slides,self.gains,self.weights,self.base,self.base_scale,self.goal_bonus,output])
        return output.cpu().numpy()

    def choose_batch(self, boards, masks):
        from src.game import values_to_levels
        scores = self.scores(values_to_levels(boards))
        if not np.array_equal(np.isfinite(scores), masks):
            raise ValueError("GPU and environment legal masks differ")
        return scores.argmax(1)

    def save(self, path):
        cfg = dict(patterns=self.patterns,radix=self.radix,optimistic=self.optimistic,base_scale=self.base_scale,
                   goal_bonus=self.goal_bonus,temporal_coherence=self.temporal_coherence,td_clip=self.td_clip,
                   trace_steps=self.trace_steps,trace_decay=self.trace_decay,stage_level=self.stage_level)
        arrays = {name:getattr(self,name).cpu() for name in ("base","weights","signed","absolute") if getattr(self,name) is not None}
        with Path(path).open("xb") as f:
            torch.save(dict(config=cfg, tensors=arrays),f)

    @classmethod
    def load(cls, path):
        data = torch.load(path,weights_only=True,map_location="cpu")
        model = cls(**data["config"])
        for name, value in data["tensors"].items():
            getattr(model,name).copy_(value)
        return model
