"""Multi-role self-attention for WanTransformer3DModel: per-role copies of the 40 self-attention layers on one shared
backbone, one role active at a time.

DMD2 with self-attention finetuning needs three networks that only differ in their self-attention (the part the history
stage trains): the frozen teacher, the student (generator) and the fake score (critic). block.self_attn becomes a
MultiRoleSelfAttention whose .roles holds one WanSelfAttention per role; the role read at call time picks the copy
(role None -> the teacher). Everything else (cross-attention, FFN, embeddings, head), the SPARC attention state and its
masks exist once for all roles.

The role is a plain attribute of a shared SelfAttentionRoleState, which gradient checkpointing reads again when it
recomputes a block in backward: keep the role of a forward set until its backward is done (self_attn_role(...) around both).

Parameter names: blocks.{i}.self_attn.roles.{role}.{q,k,v,o,norm_q,norm_k}.*; role_named_parameters maps them to the
self_attn.safetensors layout of the history stage (blocks.{i}.self_attn.q.weight, ...), so a saved role loads anywhere a
history-stage self-attention does (--transformer-path).
"""

import contextlib
import copy

import torch.nn as nn

TEACHER = "teacher"


class SelfAttentionRoleState:
    """The active role (None: the teacher), shared by every MultiRoleSelfAttention of a model."""

    def __init__(self):
        self.role = None


class MultiRoleSelfAttention(nn.Module):
    def __init__(self, attns: dict, state: SelfAttentionRoleState):
        super().__init__()
        self.roles = nn.ModuleDict(attns)
        self.role_state = state

    def forward(self, *args, **kwargs):
        return self.roles[self.role_state.role or TEACHER](*args, **kwargs)


def inject_self_attn_roles(model, roles) -> SelfAttentionRoleState:
    """Every role of `roles` starts as a copy of the current self-attention of each block, which becomes the teacher.

    Call after enable_sparc_attention: the copies keep the patched forward (rebound to the copy) and share the model's
    SPARC state.
    """
    state = SelfAttentionRoleState()
    sparc_state = getattr(model, "sparc_state", None)
    for block in model.blocks:
        attn = block.self_attn
        copies = {TEACHER: attn}
        for role in roles:
            # A fresh memo per copy; the SPARC state is shared, not copied.
            copies[role] = copy.deepcopy(attn, memo={id(sparc_state): sparc_state} if sparc_state is not None else {})
        block.self_attn = MultiRoleSelfAttention(copies, state)
    model.self_attn_role_state = state
    return state


@contextlib.contextmanager
def self_attn_role(model, role):
    state = model.self_attn_role_state
    previous, state.role = state.role, role
    try:
        yield
    finally:
        state.role = previous


def role_modules(model, role) -> list[nn.Module]:
    return [block.self_attn.roles[role] for block in model.blocks]


def role_named_parameters(model, role) -> list[tuple[str, nn.Parameter]]:
    """(name in the self_attn.safetensors layout, parameter) of one role."""
    return [(f"blocks.{index}.self_attn.{name}", param)
            for index, module in enumerate(role_modules(model, role)) for name, param in module.named_parameters()]


def load_role_self_attn(model, role, state: dict) -> None:
    """Copy a self_attn.safetensors state dict (history-stage layout) into one role (before sharding)."""
    params = dict(role_named_parameters(model, role))
    if set(state) != set(params):
        raise RuntimeError(f"self-attention mismatch: missing {sorted(set(params) - set(state))[:4]}, "
                           f"unexpected {sorted(set(state) - set(params))[:4]}")
    for name, param in params.items():
        param.data.copy_(state[name])
