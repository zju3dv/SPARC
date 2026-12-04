"""Multi-role LoRA for WanTransformer3DModel: several LoRA adapters on one frozen backbone, one active at a time.

DMD2 needs three networks that only differ by their LoRA: the frozen teacher (no LoRA), the student (generator) and
the fake score (critic). Every target nn.Linear is wrapped by a MultiLoRALinear holding one (A, B) pair per role, and
the role read at call time decides which pair is added:

    y = base(x) + (alpha / rank) * B_role(A_role(x)),   role None -> y = base(x)

so the 14B backbone, the SPARC attention state and its masks exist once for all three roles. The role is a plain
attribute of a shared LoRARoleState (not a module), which gradient checkpointing reads again when it recomputes a
block in backward: keep the role of a forward set until its backward is done (lora_role(...) around both).

LoRA weights stay in fp32 (the backbone is bf16); under autocast the two small GEMMs run in bf16 like the base layer.
Merging them into the bf16 weights would round the small update away (an update of 1e-4 is below the bf16 ULP of a
0.02 weight), so inference keeps them as separate layers too.

Saved format (safetensors, one file per role): "{module}.lora_A.weight" [rank, in] / "{module}.lora_B.weight"
[out, rank] with {module} the path of the wrapped nn.Linear (e.g. blocks.0.self_attn.q), metadata rank / alpha.
"""

import contextlib
import math
from pathlib import Path

import torch
import torch.nn as nn
from safetensors import safe_open
from safetensors.torch import save_file

DEFAULT_LORA_TARGETS = ("self_attn.q", "self_attn.k", "self_attn.v", "self_attn.o",
                        "cross_attn.q", "cross_attn.k", "cross_attn.v", "cross_attn.o", "ffn.0", "ffn.2")


class LoRARoleState:
    """The active role (None: base weights only), shared by every MultiLoRALinear of a model."""

    def __init__(self):
        self.role = None


class MultiLoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, roles, rank: int, alpha: float, state: LoRARoleState):
        super().__init__()
        self.base = base
        self.rank, self.alpha, self.scale = rank, alpha, alpha / rank
        self.lora_A = nn.ModuleDict({role: nn.Linear(base.in_features, rank, bias=False) for role in roles})
        self.lora_B = nn.ModuleDict({role: nn.Linear(rank, base.out_features, bias=False) for role in roles})
        for role in roles:
            nn.init.kaiming_uniform_(self.lora_A[role].weight, a=math.sqrt(5))
            nn.init.zeros_(self.lora_B[role].weight)
        self.lora_state = state

    @property
    def weight(self):
        return self.base.weight

    @property
    def bias(self):
        return self.base.bias

    def forward(self, x):
        out = self.base(x)
        role = self.lora_state.role
        if role is None or role not in self.lora_A:
            return out
        return out + self.lora_B[role](self.lora_A[role](x)) * self.scale


def _wrapped_linears(model):
    return [(name, module) for name, module in model.named_modules() if isinstance(module, MultiLoRALinear)]


def inject_multi_lora(model, roles, rank: int = 32, alpha: float = 32.0, targets=DEFAULT_LORA_TARGETS) -> LoRARoleState:
    """Wrap every nn.Linear of model.blocks whose path ends with one of targets; LoRA weights are created in fp32 on the
    device of the wrapped layer. Load the backbone weights before (the wrapped weights move under .base)."""
    state = LoRARoleState()
    count = 0
    for block in model.blocks:
        for name, module in list(block.named_modules()):
            for child_name, child in list(module.named_children()):
                path = f"{name}.{child_name}" if name else child_name
                if isinstance(child, nn.Linear) and not isinstance(child, MultiLoRALinear) and path in targets:
                    wrapper = MultiLoRALinear(child, roles, rank, alpha, state)
                    wrapper.lora_A.to(device=child.weight.device, dtype=torch.float32)
                    wrapper.lora_B.to(device=child.weight.device, dtype=torch.float32)
                    setattr(module, child_name, wrapper)
                    count += 1
    if count != len(model.blocks) * len(targets):
        raise RuntimeError(f"wrapped {count} linears, expected {len(model.blocks)} blocks x {len(targets)} targets")
    model.lora_state = state
    return state


@contextlib.contextmanager
def lora_role(model, role):
    state = model.lora_state
    previous, state.role = state.role, role
    try:
        yield
    finally:
        state.role = previous


def lora_parameters(model, role) -> list[nn.Parameter]:
    params = []
    for _, module in _wrapped_linears(model):
        params += [module.lora_A[role].weight, module.lora_B[role].weight]
    return params


def lora_state_dict(model, role) -> dict:
    state = {}
    for name, module in _wrapped_linears(model):
        state[f"{name}.lora_A.weight"] = module.lora_A[role].weight.detach().float().cpu().contiguous()
        state[f"{name}.lora_B.weight"] = module.lora_B[role].weight.detach().float().cpu().contiguous()
    return state


def save_lora(model, role, path: Path, extra_metadata: dict | None = None) -> None:
    modules = _wrapped_linears(model)
    metadata = {"rank": str(modules[0][1].rank), "alpha": str(modules[0][1].alpha), **(extra_metadata or {})}
    tmp = Path(path).with_name(Path(path).name + ".tmp")
    save_file(lora_state_dict(model, role), str(tmp), metadata=metadata)
    tmp.replace(path)


def read_lora(path: Path) -> tuple[dict, dict]:
    with safe_open(str(path), framework="pt") as f:
        return {key: f.get_tensor(key) for key in f.keys()}, f.metadata() or {}


@torch.no_grad()
def load_lora(model, role, path_or_state) -> None:
    state = read_lora(path_or_state)[0] if isinstance(path_or_state, (str, Path)) else path_or_state
    modules = dict(_wrapped_linears(model))
    expected = {f"{name}.lora_{ab}.weight" for name in modules for ab in "AB"}
    if set(state) != expected:
        raise RuntimeError(f"LoRA mismatch: missing {sorted(expected - set(state))[:4]}, unexpected {sorted(set(state) - expected)[:4]}")
    for name, module in modules.items():
        module.lora_A[role].weight.copy_(state[f"{name}.lora_A.weight"])
        module.lora_B[role].weight.copy_(state[f"{name}.lora_B.weight"])


def attach_lora_for_inference(model, path: Path, role: str = "student"):
    """Inject a single-role LoRA (rank / alpha from the file) and keep it active; returns the role state."""
    state, metadata = read_lora(path)
    rank = int(metadata.get("rank", next(v for k, v in state.items() if k.endswith("lora_A.weight")).shape[0]))
    alpha = float(metadata.get("alpha", rank))
    targets = sorted({key.split(".", 2)[2].rsplit(".lora_", 1)[0] for key in state})
    roles = inject_multi_lora(model, [role], rank, alpha, targets)
    load_lora(model, role, state)
    roles.role = role
    return roles
