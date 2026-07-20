import torch
from torch import nn
import torch.nn.functional as F
from einops import rearrange

def modulate(x, shift, scale):
    """AdaLN-zero modulation"""
    return x * (1 + scale) + shift

class SIGReg(torch.nn.Module):
    """Sketch Isotropic Gaussian Regularizer (single-GPU!)"""

    def __init__(self, knots=17, num_proj=1024):
        super().__init__()
        self.num_proj = num_proj
        t = torch.linspace(0, 3, knots, dtype=torch.float32)
        dt = 3 / (knots - 1)
        weights = torch.full((knots,), 2 * dt, dtype=torch.float32)
        weights[[0, -1]] = dt
        window = torch.exp(-t.square() / 2.0)
        self.register_buffer("t", t)
        self.register_buffer("phi", window)
        self.register_buffer("weights", weights * window)

    def forward(self, proj):
        """
        proj: (T, B, D)
        """
        # sample random projections
        A = torch.randn(proj.size(-1), self.num_proj, device=proj.device)
        A = A.div_(A.norm(p=2, dim=0))
        # compute the epps-pulley statistic
        x_t = (proj @ A).unsqueeze(-1) * self.t
        err = (x_t.cos().mean(-3) - self.phi).square() + x_t.sin().mean(-3).square()
        statistic = (err @ self.weights) * proj.size(-2)
        return statistic.mean() # average over projections and time

class FeedForward(nn.Module):
    """FeedForward network used in Transformers"""

    def __init__(self, dim, hidden_dim, dropout=0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class Attention(nn.Module):
    """Scaled dot-product attention with causal masking"""

    def __init__(self, dim, heads=8, dim_head=64, dropout=0.0):
        super().__init__()
        inner_dim = dim_head * heads
        project_out = not (heads == 1 and dim_head == dim)
        self.heads = heads
        self.scale = dim_head**-0.5
        self.dropout = dropout
        self.norm = nn.LayerNorm(dim)
        self.attend = nn.Softmax(dim=-1)
        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)
        self.to_out = (
            nn.Sequential(nn.Linear(inner_dim, dim), nn.Dropout(dropout))
            if project_out
            else nn.Identity()
        )

    def forward(self, x, causal=True):
        """
        x : (B, T, D)
        """
        x = self.norm(x)
        drop = self.dropout if self.training else 0.0
        qkv = self.to_qkv(x).chunk(3, dim=-1)  # q, k, v: (B, heads, T, dim_head)
        q, k, v = (rearrange(t, "b t (h d) -> b h t d", h=self.heads) for t in qkv)
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=drop, is_causal=causal)
        out = rearrange(out, "b h t d -> b t (h d)")
        return self.to_out(out)


class CrossAttention(nn.Module):
    """Cross-attention: x attends to context"""

    def __init__(self, dim, heads=8, dim_head=64, dropout=0.0):
        super().__init__()
        inner_dim = dim_head * heads
        project_out = not (heads == 1 and dim_head == dim)
        self.heads = heads
        self.scale = dim_head**-0.5
        self.dropout = dropout
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.to_q = nn.Linear(dim, inner_dim, bias=False)
        self.to_kv = nn.Linear(dim, inner_dim * 2, bias=False)
        self.to_out = (
            nn.Sequential(nn.Linear(inner_dim, dim), nn.Dropout(dropout))
            if project_out
            else nn.Identity()
        )

    def forward(self, x, context):
        """
        x: (B, T, D) - queries (state)
        context: (B, S, D) - keys/values (action)
        """
        x = self.norm_q(x)
        context = self.norm_kv(context)
        drop = self.dropout if self.training else 0.0

        q = rearrange(self.to_q(x), "b t (h d) -> b h t d", h=self.heads)
        kv = self.to_kv(context).chunk(2, dim=-1)
        k, v = (rearrange(t, "b s (h d) -> b h s d", h=self.heads) for t in kv)

        # No causal mask for cross-attention — action can attend to all state
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=drop, is_causal=False)
        out = rearrange(out, "b h t d -> b t (h d)")
        return self.to_out(out)


class ConditionalBlock(nn.Module):
    """Transformer block with AdaLN-zero conditioning"""

    def __init__(self, dim, heads, dim_head, mlp_dim, dropout=0.0):
        super().__init__()

        self.attn = Attention(dim, heads=heads, dim_head=dim_head, dropout=dropout)
        self.mlp = FeedForward(dim, mlp_dim, dropout=dropout)
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(), nn.Linear(dim, 6 * dim, bias=True)
        )

        nn.init.constant_(self.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.adaLN_modulation[-1].bias, 0)

    def forward(self, x, c):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.adaLN_modulation(c).chunk(6, dim=-1)
        )
        x = x + gate_msa * self.attn(modulate(self.norm1(x), shift_msa, scale_msa))
        x = x + gate_mlp * self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))
        return x


class ConditionalBlockRandomInit(nn.Module):
    """Transformer block with AdaLN conditioning — Kaiming init (no zero-init)"""

    def __init__(self, dim, heads, dim_head, mlp_dim, dropout=0.0):
        super().__init__()

        self.attn = Attention(dim, heads=heads, dim_head=dim_head, dropout=dropout)
        self.mlp = FeedForward(dim, mlp_dim, dropout=dropout)
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(), nn.Linear(dim, 6 * dim, bias=True)
        )
        # NO zero-init — use PyTorch default Kaiming initialization
        # This ensures action has an immediate effect from step 0

    def forward(self, x, c):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.adaLN_modulation(c).chunk(6, dim=-1)
        )
        x = x + gate_msa * self.attn(modulate(self.norm1(x), shift_msa, scale_msa))
        x = x + gate_mlp * self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))
        return x


class CrossAttentionBlock(nn.Module):
    """Transformer block with Cross-Attention for action conditioning.
    
    State self-attends, then cross-attends to action embeddings.
    """

    def __init__(self, dim, heads, dim_head, mlp_dim, dropout=0.0):
        super().__init__()
        self.self_attn = Attention(dim, heads=heads, dim_head=dim_head, dropout=dropout)
        self.cross_attn = CrossAttention(dim, heads=heads, dim_head=dim_head, dropout=dropout)
        self.mlp = FeedForward(dim, mlp_dim, dropout=dropout)
        # Learnable gate for cross-attention (initialized to 1 so action matters from start)
        self.cross_gate = nn.Parameter(torch.ones(1))

    def forward(self, x, context):
        # Self-attention (causal)
        x = x + self.self_attn(x, causal=True)
        # Cross-attention to action
        x = x + self.cross_gate * self.cross_attn(x, context)
        # MLP
        x = x + self.mlp(x)
        return x


class Block(nn.Module):
    """Standard Transformer block"""

    def __init__(self, dim, heads, dim_head, mlp_dim, dropout=0.0):
        super().__init__()

        self.attn = Attention(dim, heads=heads, dim_head=dim_head, dropout=dropout)
        self.mlp = FeedForward(dim, mlp_dim, dropout=dropout)
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class Transformer(nn.Module):
    """Standard Transformer with support for different block types"""

    def __init__(
        self,
        input_dim,
        hidden_dim,
        output_dim,
        depth,
        heads,
        dim_head,
        mlp_dim,
        dropout=0.0,
        block_class=Block,
        cond_input_dim=None,  # dimension for condition projection (cross-attn)
    ):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim)
        self.layers = nn.ModuleList([])

        self.input_proj = (
            nn.Linear(input_dim, hidden_dim)
            if input_dim != hidden_dim
            else nn.Identity()
        )

        self.cond_proj = (
            nn.Linear(cond_input_dim or input_dim, hidden_dim)
            if (cond_input_dim or input_dim) != hidden_dim
            else nn.Identity()
        )

        self.output_proj = (
            nn.Linear(hidden_dim, output_dim)
            if hidden_dim != output_dim
            else nn.Identity()
        )

        for _ in range(depth):
            self.layers.append(
                block_class(hidden_dim, heads, dim_head, mlp_dim, dropout)
            )

    def forward(self, x, c=None):
        if hasattr(self, "input_proj"):
            x = self.input_proj(x)

        if c is not None and hasattr(self, "cond_proj"):
            c = self.cond_proj(c)

        for block in self.layers:
            if isinstance(block, (Block, ActionPrefixBlock)):
                x = block(x)
            elif isinstance(block, CrossAttentionBlock):
                x = block(x, c)
            else:
                # ConditionalBlock or ConditionalBlockRandomInit
                x = block(x, c)
        x = self.norm(x)

        if hasattr(self, "output_proj"):
            x = self.output_proj(x)
        return x


class Embedder(nn.Module):
    def __init__(
        self,
        input_dim=10,
        smoothed_dim=10,
        emb_dim=10,
        mlp_scale=4,
    ):
        super().__init__()
        self.patch_embed = nn.Conv1d(input_dim, smoothed_dim, kernel_size=1, stride=1)
        self.embed = nn.Sequential(
            nn.Linear(smoothed_dim, mlp_scale * emb_dim),
            nn.SiLU(),
            nn.Linear(mlp_scale * emb_dim, emb_dim),
        )

    def forward(self, x):
        """
        x: (B, T, D)
        """
        x = x.float()
        x = x.permute(0, 2, 1)
        x = self.patch_embed(x)
        x = x.permute(0, 2, 1)
        x = self.embed(x)
        return x


class MLP(nn.Module):
    """Simple MLP with optional normalization and activation"""

    def __init__(
        self,
        input_dim,
        hidden_dim,
        output_dim=None,
        norm_fn=nn.LayerNorm,
        act_fn=nn.GELU,
    ):
        super().__init__()
        norm_fn = norm_fn(hidden_dim) if norm_fn is not None else nn.Identity()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            norm_fn,
            act_fn(),
            nn.Linear(hidden_dim, output_dim or input_dim),
        )

    def forward(self, x):
        """
        x: (B*T, D)
        """
        return self.net(x)


class InverseDynamicsModel(nn.Module):
    """Inverse Dynamics Model: predict action from (z_t, z_{t+1}).
    
    If the world model is action-sensitive, the transition (z_t -> z_{t+1})
    must encode information about the action a_t. This module tries to 
    recover a_t from the pair, and the loss forces z transitions to 
    carry action information.
    
    This is inspired by MineWorld's IDM evaluation metric, but we use it
    as an auxiliary training loss.
    """

    def __init__(self, z_dim, action_dim, hidden_dim=512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(z_dim * 2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, z_t, z_tp1):
        """
        z_t:   (B, D) state at time t
        z_tp1: (B, D) state at time t+1
        Returns: (B, action_dim) predicted raw action
        """
        return self.net(torch.cat([z_t, z_tp1], dim=-1))


class StructuredInverseDynamicsModel(nn.Module):
    """Step-wise structured deterministic/heteroscedastic IDM.

    The world model consumes chunked actions of shape ``frameskip * raw_dim``.
    This IDM keeps the same target space, but predicts it as a short sequence:

      - reshape target into ``(frameskip, raw_dim)``
      - predict camera channels per micro-step with a conditional Gaussian head
      - predict non-camera channels per micro-step with a dedicated regression head

    This preserves the current stop-gradient training behavior while making
    the inverse-dynamics readout respect the internal temporal structure of a
    chunk.
    """

    def __init__(
        self,
        z_dim,
        action_dim,
        hidden_dim=512,
        frameskip=4,
        camera_nll=True,
        min_log_var=-6.0,
        max_log_var=2.0,
        init_scale=1e-3,
    ):
        super().__init__()
        raw_dim = action_dim // frameskip
        if raw_dim * frameskip != action_dim:
            raise ValueError(f"action_dim={action_dim} not divisible by frameskip={frameskip}")

        camera_idx = []
        button_idx = []
        for t in range(frameskip):
            base = t * raw_dim
            camera_idx.extend([base + 0, base + 1])
            button_idx.extend(range(base + 2, base + raw_dim))

        self.frameskip = frameskip
        self.raw_dim = raw_dim
        self.action_dim = action_dim
        self.camera_nll = camera_nll
        self.min_log_var = min_log_var
        self.max_log_var = max_log_var
        self.step_hidden_dim = hidden_dim

        self.register_buffer("camera_idx", torch.tensor(camera_idx, dtype=torch.long), persistent=False)
        self.register_buffer("button_idx", torch.tensor(button_idx, dtype=torch.long), persistent=False)
        self.register_buffer("step_camera_idx", torch.tensor([0, 1], dtype=torch.long), persistent=False)
        self.register_buffer(
            "step_button_idx", torch.tensor(list(range(2, raw_dim)), dtype=torch.long), persistent=False
        )

        self.trunk = nn.Sequential(
            nn.Linear(z_dim * 2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        self.step_proj = nn.Linear(hidden_dim, frameskip * hidden_dim)
        self.button_head = nn.Linear(hidden_dim, raw_dim - 2)
        self.camera_mu_head = nn.Linear(hidden_dim, 2)
        self.camera_logvar_head = nn.Linear(hidden_dim, 2) if camera_nll else None

        for m in self.trunk:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
        nn.init.xavier_uniform_(self.step_proj.weight)
        nn.init.zeros_(self.step_proj.bias)

        nn.init.normal_(self.button_head.weight, mean=0.0, std=init_scale)
        nn.init.zeros_(self.button_head.bias)
        nn.init.normal_(self.camera_mu_head.weight, mean=0.0, std=init_scale)
        nn.init.zeros_(self.camera_mu_head.bias)
        if self.camera_logvar_head is not None:
            nn.init.zeros_(self.camera_logvar_head.weight)
            nn.init.zeros_(self.camera_logvar_head.bias)

    def forward(self, z_t, z_tp1):
        h = self.trunk(torch.cat([z_t, z_tp1], dim=-1))
        h = self.step_proj(h).view(h.size(0), self.frameskip, self.step_hidden_dim)
        button_pred = self.button_head(h)
        camera_mu = self.camera_mu_head(h)
        if self.camera_logvar_head is not None:
            camera_logvar = self.camera_logvar_head(h).clamp(self.min_log_var, self.max_log_var)
        else:
            camera_logvar = torch.zeros_like(camera_mu)
        return button_pred, camera_mu, camera_logvar

    def assemble_action(self, button_pred, camera_pred):
        out = torch.zeros(
            button_pred.size(0),
            self.frameskip,
            self.raw_dim,
            device=button_pred.device,
            dtype=button_pred.dtype,
        )
        out[:, :, self.step_button_idx] = button_pred
        out[:, :, self.step_camera_idx] = camera_pred
        return out.reshape(button_pred.size(0), self.action_dim)

    def compute_loss(
        self,
        z_t,
        z_tp1,
        action,
        *,
        button_loss_type="smooth_l1",
        camera_weight=1.0,
        button_weight=1.0,
        residual_reg_weight=0.0,
        residual_var_target=1.0,
    ):
        button_pred, camera_mu, camera_logvar = self.forward(z_t, z_tp1)
        action_steps = action.view(action.size(0), self.frameskip, self.raw_dim)
        gt_button = action_steps.index_select(-1, self.step_button_idx)
        gt_camera = action_steps.index_select(-1, self.step_camera_idx)

        if button_loss_type == "mse":
            button_loss = F.mse_loss(button_pred, gt_button)
        else:
            button_loss = F.smooth_l1_loss(button_pred, gt_button)

        if self.camera_nll:
            camera_var = camera_logvar.exp()
            camera_loss = 0.5 * (camera_logvar + (gt_camera - camera_mu).pow(2) / camera_var).mean()
        else:
            camera_var = None
            camera_loss = F.mse_loss(camera_mu, gt_camera)

        loss = float(button_weight) * button_loss + float(camera_weight) * camera_loss

        pred_action = self.assemble_action(button_pred, camera_mu)
        metrics = {
            "idm_loss_buttons": button_loss.detach(),
            "idm_loss_camera": camera_loss.detach(),
        }

        if self.camera_nll:
            metrics["idm_camera_logvar_mean"] = camera_logvar.mean().detach()
            metrics["idm_camera_sigma_mean"] = camera_logvar.exp().sqrt().mean().detach()

        if residual_reg_weight > 0:
            residual = pred_action - action
            res_cam = residual.index_select(-1, self.camera_idx)
            res_btn = residual.index_select(-1, self.button_idx)

            def _gauss_reg(x):
                mean = x.mean(dim=0)
                var = x.var(dim=0, unbiased=False)
                return mean.pow(2).mean() + (var - residual_var_target).pow(2).mean()

            reg_cam = _gauss_reg(res_cam)
            reg_btn = _gauss_reg(res_btn)
            reg_total = float(camera_weight) * reg_cam + float(button_weight) * reg_btn
            loss = loss + float(residual_reg_weight) * reg_total
            metrics["idm_residual_reg_camera"] = reg_cam.detach()
            metrics["idm_residual_reg_buttons"] = reg_btn.detach()
            metrics["idm_residual_reg_total"] = reg_total.detach()

        return loss, pred_action, metrics


class FamilyAwareInverseDynamicsModel(nn.Module):
    """Step-wise family-aware IDM.

    Each micro-step predicts action families separately:
      - move family
      - camera family
      - interact family
      - misc family

    A per-step family gate predicts which family dominates the transition.
    The family gate is supervised from the ground-truth chunk action itself.
    """

    def __init__(
        self,
        z_dim,
        action_dim,
        hidden_dim=512,
        frameskip=4,
        camera_nll=True,
        min_log_var=-6.0,
        max_log_var=2.0,
        init_scale=1e-3,
    ):
        super().__init__()
        raw_dim = action_dim // frameskip
        if raw_dim != 25 or raw_dim * frameskip != action_dim:
            raise ValueError(
                f"FamilyAwareInverseDynamicsModel expects raw_dim=25, got action_dim={action_dim}, frameskip={frameskip}"
            )

        self.frameskip = frameskip
        self.raw_dim = raw_dim
        self.action_dim = action_dim
        self.camera_nll = camera_nll
        self.min_log_var = min_log_var
        self.max_log_var = max_log_var
        self.step_hidden_dim = hidden_dim

        self.register_buffer("camera_idx_step", torch.tensor([0, 1], dtype=torch.long), persistent=False)
        self.register_buffer(
            "move_idx_step", torch.tensor([4, 6, 8, 9, 10, 11, 12, 13, 14], dtype=torch.long), persistent=False
        )
        self.register_buffer("interact_idx_step", torch.tensor([3, 5, 15, 16], dtype=torch.long), persistent=False)
        self.register_buffer(
            "misc_idx_step", torch.tensor([2, 7, 17, 18, 19, 20, 21, 22, 23, 24], dtype=torch.long), persistent=False
        )

        self.trunk = nn.Sequential(
            nn.Linear(z_dim * 2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        self.step_proj = nn.Linear(hidden_dim, frameskip * hidden_dim)
        self.family_gate = nn.Linear(hidden_dim, 4)
        self.move_head = nn.Linear(hidden_dim, len(self.move_idx_step))
        self.camera_mu_head = nn.Linear(hidden_dim, len(self.camera_idx_step))
        self.camera_logvar_head = nn.Linear(hidden_dim, len(self.camera_idx_step)) if camera_nll else None
        self.interact_head = nn.Linear(hidden_dim, len(self.interact_idx_step))
        self.misc_head = nn.Linear(hidden_dim, len(self.misc_idx_step))

        for m in self.trunk:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
        nn.init.xavier_uniform_(self.step_proj.weight)
        nn.init.zeros_(self.step_proj.bias)

        for head in (self.family_gate, self.move_head, self.camera_mu_head, self.interact_head, self.misc_head):
            nn.init.normal_(head.weight, mean=0.0, std=init_scale)
            nn.init.zeros_(head.bias)
        if self.camera_logvar_head is not None:
            nn.init.zeros_(self.camera_logvar_head.weight)
            nn.init.zeros_(self.camera_logvar_head.bias)

    def forward(self, z_t, z_tp1):
        h = self.trunk(torch.cat([z_t, z_tp1], dim=-1))
        h = self.step_proj(h).view(h.size(0), self.frameskip, self.step_hidden_dim)
        gate_logits = self.family_gate(h)
        move_pred = self.move_head(h)
        camera_mu = self.camera_mu_head(h)
        if self.camera_logvar_head is not None:
            camera_logvar = self.camera_logvar_head(h).clamp(self.min_log_var, self.max_log_var)
        else:
            camera_logvar = torch.zeros_like(camera_mu)
        interact_pred = self.interact_head(h)
        misc_pred = self.misc_head(h)
        return gate_logits, move_pred, camera_mu, camera_logvar, interact_pred, misc_pred

    def _family_targets(self, action_steps):
        family_energy = torch.stack(
            [
                action_steps.index_select(-1, self.move_idx_step).abs().sum(dim=-1),
                action_steps.index_select(-1, self.camera_idx_step).abs().sum(dim=-1),
                action_steps.index_select(-1, self.interact_idx_step).abs().sum(dim=-1),
                action_steps.index_select(-1, self.misc_idx_step).abs().sum(dim=-1),
            ],
            dim=-1,
        )
        return family_energy.argmax(dim=-1)

    def assemble_action(self, move_pred, camera_mu, interact_pred, misc_pred):
        out = torch.zeros(
            move_pred.size(0),
            self.frameskip,
            self.raw_dim,
            device=move_pred.device,
            dtype=move_pred.dtype,
        )
        out[:, :, self.move_idx_step] = move_pred
        out[:, :, self.camera_idx_step] = camera_mu
        out[:, :, self.interact_idx_step] = interact_pred
        out[:, :, self.misc_idx_step] = misc_pred
        return out.reshape(move_pred.size(0), self.action_dim)

    def compute_loss(
        self,
        z_t,
        z_tp1,
        action,
        *,
        camera_weight=1.5,
        move_weight=1.0,
        interact_weight=1.0,
        misc_weight=1.0,
        gate_weight=0.2,
        button_loss_type="smooth_l1",
    ):
        gate_logits, move_pred, camera_mu, camera_logvar, interact_pred, misc_pred = self.forward(z_t, z_tp1)
        action_steps = action.view(action.size(0), self.frameskip, self.raw_dim)
        gt_move = action_steps.index_select(-1, self.move_idx_step)
        gt_camera = action_steps.index_select(-1, self.camera_idx_step)
        gt_interact = action_steps.index_select(-1, self.interact_idx_step)
        gt_misc = action_steps.index_select(-1, self.misc_idx_step)

        if button_loss_type == "mse":
            button_loss_fn = F.mse_loss
        else:
            button_loss_fn = F.smooth_l1_loss

        move_loss = button_loss_fn(move_pred, gt_move)
        interact_loss = button_loss_fn(interact_pred, gt_interact)
        misc_loss = button_loss_fn(misc_pred, gt_misc)
        if self.camera_nll:
            camera_var = camera_logvar.exp()
            camera_loss = 0.5 * (camera_logvar + (gt_camera - camera_mu).pow(2) / camera_var).mean()
        else:
            camera_loss = F.mse_loss(camera_mu, gt_camera)

        family_target = self._family_targets(action_steps)
        gate_loss = F.cross_entropy(gate_logits.reshape(-1, gate_logits.size(-1)), family_target.reshape(-1))

        loss = (
            float(move_weight) * move_loss
            + float(camera_weight) * camera_loss
            + float(interact_weight) * interact_loss
            + float(misc_weight) * misc_loss
            + float(gate_weight) * gate_loss
        )

        gate_probs = torch.softmax(gate_logits, dim=-1)
        gate_acc = (gate_logits.argmax(dim=-1) == family_target).float().mean()
        gate_entropy = -(gate_probs * gate_probs.clamp_min(1e-8).log()).sum(dim=-1).mean()
        pred_action = self.assemble_action(move_pred, camera_mu, interact_pred, misc_pred)
        metrics = {
            "idm_loss_move": move_loss.detach(),
            "idm_loss_camera": camera_loss.detach(),
            "idm_loss_interact": interact_loss.detach(),
            "idm_loss_misc": misc_loss.detach(),
            "idm_gate_loss": gate_loss.detach(),
            "idm_gate_acc": gate_acc.detach(),
            "idm_gate_entropy": gate_entropy.detach(),
        }
        if self.camera_nll:
            metrics["idm_camera_logvar_mean"] = camera_logvar.mean().detach()
            metrics["idm_camera_sigma_mean"] = camera_logvar.exp().sqrt().mean().detach()
        return loss, pred_action, metrics


class VariationalInverseDynamicsModel(nn.Module):
    """Variational Inverse Dynamics Model with Information Bottleneck.
    
    Predicts action from (z_t, z_{t+1}) using a probabilistic model:
        q_phi(a_t | z_t, z_{t+1}) = N(mu_phi(z_t, z_{t+1}), diag(sigma^2_phi(z_t, z_{t+1})))
    
    With prior p(a_t) = N(0, I), the loss is:
        L = NLL(a_t; mu, sigma^2) + beta * KL(q_phi || p)
    
    Key theoretical properties:
    1. KL term bounds the mutual information: I(a_t; z_t, z_{t+1}) <= E[KL]
    2. sigma^2 provides automatic gradient scaling — prevents gradient explosion
       (when IDM is uncertain, sigma is large, gradients to z are small)
    3. beta interpolates between unconstrained IDM (beta=0) and frozen IDM (beta->inf)
    4. the stop-gradient formulation can be viewed as a limiting case;
       VIDM provides a smoother relaxation
    
    Reference:
        - Alemi et al., "A Variational Bound on Mutual Information", 2017 (VIB)
        - Higgins et al., "beta-VAE", 2017
    """

    def __init__(self, z_dim, action_dim, hidden_dim=512, beta=1e-3, min_log_var=-10.0, max_log_var=4.0):
        super().__init__()
        self.beta = beta
        self.min_log_var = min_log_var
        self.max_log_var = max_log_var
        
        # Shared trunk
        self.trunk = nn.Sequential(
            nn.Linear(z_dim * 2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        # Mean head
        self.mu_head = nn.Linear(hidden_dim, action_dim)
        # Log-variance head
        self.log_var_head = nn.Linear(hidden_dim, action_dim)
        
        # Initialize log_var_head to output small values (large variance = high uncertainty)
        # This ensures initial gradients are small (automatic gradient scaling)
        nn.init.zeros_(self.log_var_head.weight)
        nn.init.constant_(self.log_var_head.bias, 0.0)  # sigma^2 = 1 at init

    def forward(self, z_t, z_tp1):
        """
        z_t:   (B, D) state at time t
        z_tp1: (B, D) state at time t+1
        Returns:
            mu:      (B, action_dim) predicted action mean
            log_var: (B, action_dim) predicted log variance (clamped)
        """
        h = self.trunk(torch.cat([z_t, z_tp1], dim=-1))
        mu = self.mu_head(h)
        log_var = self.log_var_head(h).clamp(self.min_log_var, self.max_log_var)
        return mu, log_var

    def compute_loss(self, z_t, z_tp1, action):
        """Compute Variational IDM loss + Action Sensitivity metrics.
        
        Args:
            z_t:    (B, D) latent state at time t
            z_tp1:  (B, D) latent state at time t+1  
            action: (B, A) ground-truth action
            
        Returns:
            loss:    scalar, total VIDM loss = NLL + beta * KL
            nll:     scalar, negative log-likelihood (reconstruction quality)
            kl:      scalar, KL divergence (information bottleneck)
            as_metrics: dict with Action Sensitivity monitoring metrics
        """
        mu, log_var = self.forward(z_t, z_tp1)
        var = log_var.exp()
        
        # NLL: -log q(a|z_t, z_{t+1})
        # For Gaussian: 0.5 * [log(sigma^2) + (a - mu)^2 / sigma^2]
        nll = 0.5 * (log_var + (action - mu).pow(2) / var).sum(dim=-1).mean()
        
        # KL(q || p) where p = N(0, I)
        # = 0.5 * sum_d [mu_d^2 + sigma_d^2 - 1 - log(sigma_d^2)]
        kl = 0.5 * (mu.pow(2) + var - 1.0 - log_var).sum(dim=-1).mean()
        
        loss = nll + self.beta * kl
        
        # Action Sensitivity metrics (computed from same forward pass, no extra cost)
        as_metrics = self._compute_as_metrics(mu, log_var, var, action)
        
        return loss, nll.detach(), kl.detach(), as_metrics

    def _compute_as_metrics(self, mu, log_var, var, action):
        """Compute Action Sensitivity metrics from already-computed forward pass results.
        
        Uses the variational lower bound:
            I(a_t; z_{t+1}|z_t) >= E[log q_phi(a_t|z_t,z_{t+1})] + H(a_t)
        
        Where H(a_t) ≈ (D_a / 2) * log(2*pi*e) under Gaussian approximation
        (valid since actions are normalized to ~N(0,I)).
        
        We also compute the "captured mutual information" upper bound:
            I_phi(a_t; z_t, z_{t+1}) <= E[KL(q_phi || p)]
        
        Args:
            mu:       (B, A) predicted action mean
            log_var:  (B, A) predicted log variance
            var:      (B, A) predicted variance = exp(log_var)
            action:   (B, A) ground-truth action
            
        Returns:
            dict with:
                action_sensitivity:   lower bound estimate of I(a_t; z_{t+1}|z_t)
                nll_per_dim:          NLL averaged over batch and action dims
                kl_per_dim:           KL averaged over batch and action dims
                captured_mi_upper:    E[KL(q||p)] as upper bound of captured MI
                action_entropy:       H(a_t) under Gaussian approximation
        """
        import math
        
        action_dim = action.size(-1)
        
        # NLL per dimension (for monitoring)
        nll_per_dim = 0.5 * (log_var + (action - mu).pow(2) / var).mean()
        
        # KL per dimension
        kl_per_dim = 0.5 * (mu.pow(2) + var - 1.0 - log_var).mean()
        
        # Total KL (captured MI upper bound)
        captured_mi_upper = 0.5 * (mu.pow(2) + var - 1.0 - log_var).sum(dim=-1).mean()
        
        # Action entropy under Gaussian approximation
        # H(N(0,I)) = (D_a / 2) * log(2*pi*e)
        action_entropy = 0.5 * action_dim * math.log(2 * math.pi * math.e)
        
        # Action Sensitivity lower bound
        # I(a_t; z_{t+1}|z_t) >= E[log q_phi] + H(a_t) = -NLL_total + H(a_t)
        nll_total = 0.5 * (log_var + (action - mu).pow(2) / var).sum(dim=-1).mean()
        action_sensitivity = -nll_total + action_entropy
        
        return {
            "action_sensitivity": action_sensitivity.detach(),
            "nll_per_dim": nll_per_dim.detach(),
            "kl_per_dim": kl_per_dim.detach(),
            "captured_mi_upper": captured_mi_upper.detach(),
            "action_entropy": action_entropy,  # constant, no need to detach
        }

    def compute_action_sensitivity(self, z_t, z_tp1, action):
        """Convenience method: compute Action Sensitivity from raw inputs.
        
        For efficiency, prefer using the as_metrics returned by compute_loss()
        which reuses the same forward pass. This method is useful for
        standalone evaluation (e.g., evaluation callbacks).
        """
        mu, log_var = self.forward(z_t, z_tp1)
        var = log_var.exp()
        return self._compute_as_metrics(mu, log_var, var, action)


class ActionPrefixBlock(nn.Module):
    """Transformer block for prefix action conditioning.

    Same as standard Block but accepts a combined sequence [action_prefix | state].
    No separate conditioning — action tokens participate in self-attention naturally.
    """

    def __init__(self, dim, heads, dim_head, mlp_dim, dropout=0.0):
        super().__init__()
        self.attn = Attention(dim, heads=heads, dim_head=dim_head, dropout=dropout)
        self.mlp = FeedForward(dim, mlp_dim, dropout=dropout)

    def forward(self, x):
        # Causal mask: action prefix can attend to each other,
        # state tokens attend to all action tokens + preceding states
        x = x + self.attn(x, causal=True)
        x = x + self.mlp(x)
        return x


class ARPredictor(nn.Module):
    """Autoregressive predictor with multiple action conditioning modes.

    Modes:
      - "adaln": Original adaLN-zero conditioning (ConditionalBlock)
      - "concat": Concatenate action emb to state emb as input (Block)
      - "cross_attn": Self-attn + cross-attn to action (CrossAttentionBlock)
      - "adaln_random": Same as adaln but Kaiming init (ConditionalBlockRandomInit)
      - "interleave": Interleave [s0,a0,s1,a1,...] as token sequence (Block)
      - "prefix": Action tokens as prefix [a0,...,aT,s0,...,sT] (ActionPrefixBlock)
    """

    def __init__(
        self,
        *,
        num_frames,
        depth,
        heads,
        mlp_dim,
        input_dim,
        hidden_dim,
        output_dim=None,
        dim_head=64,
        dropout=0.0,
        emb_dropout=0.0,
        action_mode="adaln",
        action_dim=None,  # required for concat/cross_attn/interleave
    ):
        super().__init__()
        self.action_mode = action_mode
        self.num_frames = num_frames
        output_dim = output_dim or input_dim

        if action_mode == "adaln":
            # Original: action conditions via adaLN-zero
            self.pos_embedding = nn.Parameter(torch.randn(1, num_frames, input_dim))
            self.dropout = nn.Dropout(emb_dropout)
            self.transformer = Transformer(
                input_dim, hidden_dim, output_dim, depth, heads,
                dim_head, mlp_dim, dropout, block_class=ConditionalBlock,
            )

        elif action_mode == "adaln_random":
            # Same architecture, Kaiming init for adaLN
            self.pos_embedding = nn.Parameter(torch.randn(1, num_frames, input_dim))
            self.dropout = nn.Dropout(emb_dropout)
            self.transformer = Transformer(
                input_dim, hidden_dim, output_dim, depth, heads,
                dim_head, mlp_dim, dropout, block_class=ConditionalBlockRandomInit,
            )

        elif action_mode == "concat":
            # Concat action emb to state emb as input — action CANNOT be ignored
            assert action_dim is not None, "action_dim required for concat mode"
            self.input_proj = nn.Linear(input_dim + action_dim, hidden_dim)
            self.pos_embedding = nn.Parameter(torch.randn(1, num_frames, hidden_dim))
            self.dropout = nn.Dropout(emb_dropout)
            self.transformer = Transformer(
                hidden_dim, hidden_dim, output_dim, depth, heads,
                dim_head, mlp_dim, dropout, block_class=Block,
            )

        elif action_mode == "cross_attn":
            # Self-attn on state + cross-attn to action embeddings
            self.pos_embedding = nn.Parameter(torch.randn(1, num_frames, input_dim))
            self.dropout = nn.Dropout(emb_dropout)
            self.transformer = Transformer(
                input_dim, hidden_dim, output_dim, depth, heads,
                dim_head, mlp_dim, dropout, block_class=CrossAttentionBlock,
                cond_input_dim=action_dim,
            )

        elif action_mode == "interleave":
            # Interleave state and action tokens: [s0, a0, s1, a1, ...]
            # Sequence length = num_frames * 2
            # Output: take positions [0, 2, 4, ...] = state positions
            assert action_dim is not None, "action_dim required for interleave mode"
            self.input_proj = nn.Linear(input_dim, hidden_dim)
            self.act_proj = nn.Linear(action_dim, hidden_dim)
            seq_len = num_frames * 2
            self.pos_embedding = nn.Parameter(torch.randn(1, seq_len, hidden_dim))
            # Learnable type embedding: 0=state, 1=action
            self.type_embedding = nn.Parameter(torch.randn(1, 2, hidden_dim))
            self.dropout = nn.Dropout(emb_dropout)
            self.transformer = Transformer(
                hidden_dim, hidden_dim, output_dim, depth, heads,
                dim_head, mlp_dim, dropout, block_class=Block,
            )

        elif action_mode == "prefix":
            # Action tokens as prefix: [a0, a1, ..., aT, s0, s1, ..., sT]
            # Sequence length = num_frames * 2
            # Output: take the last num_frames positions (state positions)
            assert action_dim is not None, "action_dim required for prefix mode"
            self.input_proj = nn.Linear(input_dim, hidden_dim)
            self.act_proj = nn.Linear(action_dim, hidden_dim)
            seq_len = num_frames * 2
            self.pos_embedding = nn.Parameter(torch.randn(1, seq_len, hidden_dim))
            # Learnable type embedding: 0=action (prefix), 1=state (suffix)
            self.type_embedding = nn.Parameter(torch.randn(1, 2, hidden_dim))
            self.dropout = nn.Dropout(emb_dropout)
            self.transformer = Transformer(
                hidden_dim, hidden_dim, output_dim, depth, heads,
                dim_head, mlp_dim, dropout, block_class=ActionPrefixBlock,
            )

        else:
            raise ValueError(f"Unknown action_mode: {action_mode}")

    def forward(self, x, c):
        """
        x: (B, T, D) state embeddings
        c: (B, T, A) action embeddings
        Returns: (B, T, output_dim) predictions
        """
        T = x.size(1)

        if self.action_mode == "adaln":
            x = x + self.pos_embedding[:, :T]
            x = self.dropout(x)
            x = self.transformer(x, c)
            return x

        elif self.action_mode == "adaln_random":
            x = x + self.pos_embedding[:, :T]
            x = self.dropout(x)
            x = self.transformer(x, c)
            return x

        elif self.action_mode == "concat":
            # Concatenate action to state along feature dim
            x = self.input_proj(torch.cat([x, c], dim=-1))  # (B, T, hidden_dim)
            x = x + self.pos_embedding[:, :T]
            x = self.dropout(x)
            x = self.transformer(x)  # no condition needed
            return x

        elif self.action_mode == "cross_attn":
            x = x + self.pos_embedding[:, :T]
            x = self.dropout(x)
            x = self.transformer(x, c)  # c is used in CrossAttentionBlock
            return x

        elif self.action_mode == "interleave":
            # Project state and action to hidden_dim
            s = self.input_proj(x)  # (B, T, H)
            a = self.act_proj(c)    # (B, T, H)

            # Interleave: [s0, a0, s1, a1, ...] -> (B, 2T, H)
            seq = torch.stack([s, a], dim=2).reshape(x.size(0), 2 * T, -1)

            # Add position + type embeddings
            type_emb = self.type_embedding.expand(x.size(0), -1, -1)
            # type_emb: (1, 2, H) -> repeat for each position
            # Positions 0,2,4,... = state, 1,3,5,... = action
            type_ids = torch.arange(2 * T, device=x.device) % 2  # [0,1,0,1,...]
            type_embeds = type_emb[:, type_ids]  # (1, 2T, H)

            seq = seq + self.pos_embedding[:, :2 * T] + type_embeds
            seq = self.dropout(seq)

            # Apply transformer with causal mask
            seq = self.transformer(seq)

            # Extract state positions (even indices) and project back
            # We only need the LAST state position for next-step prediction
            # But return all state positions for compatibility
            state_out = seq[:, 0::2, :]  # (B, T, output_dim)
            return state_out

        elif self.action_mode == "prefix":
            # Action tokens as prefix: [a0, a1, ..., aT, s0, s1, ..., sT]
            s = self.input_proj(x)  # (B, T, H)
            a = self.act_proj(c)    # (B, T, H)

            # Concatenate: action prefix + state suffix
            seq = torch.cat([a, s], dim=1)  # (B, 2T, H)

            # Add position + type embeddings
            type_emb = self.type_embedding.expand(x.size(0), -1, -1)
            # Positions 0..T-1 = action (type 0), T..2T-1 = state (type 1)
            type_ids = torch.cat([
                torch.zeros(T, device=x.device, dtype=torch.long),
                torch.ones(T, device=x.device, dtype=torch.long),
            ])
            type_embeds = type_emb[:, type_ids]  # (1, 2T, H)

            seq = seq + self.pos_embedding[:, :2 * T] + type_embeds
            seq = self.dropout(seq)

            # Apply transformer with causal mask
            seq = self.transformer(seq)

            # Extract state positions (last T tokens)
            state_out = seq[:, T:, :]  # (B, T, output_dim)
            return state_out

        return x
