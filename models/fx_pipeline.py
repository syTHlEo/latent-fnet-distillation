"""
f(X) pipeline and second-derivative zero-finding module.

Implements the latent round-trip function f(X) = AE.encode(Teacher(AE.decode(X)))
along with surface-gradient convergence-point finding and Hessian-based
training-sample refinement.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Callable, Dict, List, Optional, Tuple, Union

from models.autoencoder import BaseAutoencoder


# ---------------------------------------------------------------------------
# Type alias: a teacher layer is any callable that maps
#   [B, S, teacher_dim] -> [B, S, teacher_dim]
# ---------------------------------------------------------------------------
TeacherCallable = Callable[[torch.Tensor], torch.Tensor]


# ======================================================================== #
#  FXPipeline                                                              #
# ======================================================================== #


class FXPipeline(nn.Module):
    """Latent round-trip pipeline: f(X) = AE.encode(Teacher(AE.decode(X))).

    Wraps an autoencoder and a teacher model so that the composition
    ``decode → teacher → encode`` can be evaluated as a single callable on
    latent vectors.  The teacher is always run in ``eval`` / ``no_grad`` mode;
    the autoencoder parameters may or may not require gradients depending on
    the outer training loop.

    Args:
        ae_model:  A :class:`BaseAutoencoder` instance that provides
                   ``encode`` and ``decode`` methods.
        teacher:   A callable (or ``nn.Module``) that maps tensors of shape
                   ``[B, S, teacher_dim]`` to ``[B, S, teacher_dim]``.
        teacher_layer_idx:  Optional integer selecting *which* teacher layer
                            to use when ``teacher`` supports layer-wise
                            access.  When set, the pipeline calls
                            ``teacher`` with an extra ``layer_idx`` keyword
                            argument.  When ``None`` (default) the teacher
                            is called as a plain callable.
    """

    def __init__(
        self,
        ae_model: BaseAutoencoder,
        teacher: TeacherCallable,
        teacher_layer_idx: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.ae_model = ae_model
        self.teacher = teacher
        self.teacher_layer_idx = teacher_layer_idx

        # Freeze teacher parameters if it is an nn.Module
        if isinstance(self.teacher, nn.Module):
            self.teacher.eval()
            for param in self.teacher.parameters():
                param.requires_grad = False

    # ------------------------------------------------------------------ #
    #  Forward                                                            #
    # ------------------------------------------------------------------ #

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """Compute f(X) in latent space.

        Args:
            z: Latent tensor of shape ``[B, S, latent_dim]``.

        Returns:
            Tensor of shape ``[B, S, latent_dim]`` – the result of
            decoding *z*, passing through the teacher, and re-encoding.
        """
        B, S, D = z.shape
        assert D == self.ae_model.latent_dim, (
            f"Expected last dim {self.ae_model.latent_dim}, got {D}"
        )

        # Decode: latent → teacher space
        x_teacher = self.ae_model.decode(z)  # [B, S, teacher_dim]
        assert x_teacher.size(-1) == self.ae_model.teacher_hidden_dim

        # Teacher forward (always eval / no_grad)
        if isinstance(self.teacher, nn.Module):
            self.teacher.eval()

        with torch.no_grad():
            if self.teacher_layer_idx is not None:
                y_teacher = self.teacher(
                    x_teacher, layer_idx=self.teacher_layer_idx
                )  # [B, S, teacher_dim]
            else:
                y_teacher = self.teacher(x_teacher)  # [B, S, teacher_dim]

        assert y_teacher.shape == x_teacher.shape, (
            f"Teacher output shape {y_teacher.shape} != input shape {x_teacher.shape}"
        )

        # Encode: teacher space → latent
        z_out = self.ae_model.encode(y_teacher)  # [B, S, latent_dim]
        assert z_out.size(-1) == self.ae_model.latent_dim

        return z_out


# ======================================================================== #
#  SurfaceGradientTrainer                                                  #
# ======================================================================== #


class SurfaceGradientTrainer:
    """Gradient-descent–based convergence-point finder on the f(X) surface.

    A *convergence point* (approximate fixed point) of ``f`` is a latent
    vector ``x*`` satisfying ``‖f(x*) − x*‖ ≈ 0``.  This class locates
    such points by minimising ``‖f(x) − x‖²`` via gradient descent and
    then uses the converged anchors to build a weighted training loss for
    an approximation network.
    """

    @staticmethod
    @torch.enable_grad()
    def find_convergence_points(
        x_samples: torch.Tensor,
        f_pipeline: FXPipeline,
        num_steps: int = 100,
        lr: float = 1e-2,
    ) -> torch.Tensor:
        """Run gradient descent to find fixed points of ``f``.

        Args:
            x_samples:  Initial sample tensor of shape ``[N, S, latent_dim]``.
            f_pipeline: An :class:`FXPipeline` instance defining *f*.
            num_steps:  Number of gradient-descent iterations.
            lr:         Learning rate for the inner optimiser.

        Returns:
            Converged points, same shape as *x_samples* ``[N, S, latent_dim]``.
        """
        assert x_samples.ndim == 3, (
            f"Expected 3-D tensor [N, S, D], got shape {x_samples.shape}"
        )

        # Work on a detached, requires-grad copy
        x = x_samples.detach().clone().requires_grad_(True)
        optimiser = torch.optim.Adam([x], lr=lr)

        for step in range(num_steps):
            optimiser.zero_grad()
            fx = f_pipeline(x)  # [N, S, D]
            # Displacement loss: ‖f(x) − x‖²  (per-sample, then mean)
            displacement = fx - x
            loss = (displacement ** 2).sum(dim=(-1, -2)).mean()
            loss.backward()
            optimiser.step()

        return x.detach()

    @staticmethod
    def approximate_from_convergence(
        convergence_points: torch.Tensor,
        model: nn.Module,
        full_dataset: torch.Tensor,
        f_pipeline: FXPipeline,
        num_epochs: int = 50,
        lr: float = 1e-3,
        near_weight: float = 0.1,
        far_weight: float = 1.0,
    ) -> nn.Module:
        """Train *model* to approximate f(X) with convergence-aware weighting.

        Samples close to known convergence (fixed) points are already
        well-approximated by the identity, so they receive lower weight.
        Samples far from any convergence point receive higher weight to
        focus the model on hard regions.

        Args:
            convergence_points: Fixed-point anchors ``[K, S, D]``.
            model:              Trainable network mapping ``[B, S, D] → [B, S, D]``.
            full_dataset:       Full training data ``[N, S, D]``.
            f_pipeline:         The ground-truth f(X) pipeline.
            num_epochs:         Training epochs.
            lr:                 Optimiser learning rate.
            near_weight:        Weight for samples near convergence points.
            far_weight:         Weight for samples far from convergence points.

        Returns:
            The trained *model* (same object, modified in-place).
        """
        assert convergence_points.ndim == 3
        assert full_dataset.ndim == 3

        device = full_dataset.device
        optimiser = torch.optim.Adam(model.parameters(), lr=lr)

        # Pre-compute distance of each dataset sample to nearest conv. point
        # convergence_points: [K, S, D]  →  [K, S*D]
        K = convergence_points.size(0)
        cp_flat = convergence_points.view(K, -1)  # [K, S*D]

        N = full_dataset.size(0)
        ds_flat = full_dataset.view(N, -1)  # [N, S*D]

        # Pairwise L2 distances → [N, K]
        dists = torch.cdist(ds_flat, cp_flat, p=2)  # [N, K]
        min_dists = dists.min(dim=1).values  # [N]

        # Normalise distances to [0, 1] for stable weighting
        d_max = min_dists.max().clamp(min=1e-8)
        norm_dists = min_dists / d_max  # [N] in [0, 1]

        # Weight: linear interpolation between near_weight and far_weight
        sample_weights = near_weight + (far_weight - near_weight) * norm_dists  # [N]

        # Compute targets once (teacher is frozen)
        with torch.no_grad():
            # Process in mini-batches to conserve memory
            batch_size = max(1, min(64, N))
            targets_list: List[torch.Tensor] = []
            for i in range(0, N, batch_size):
                batch = full_dataset[i : i + batch_size]
                targets_list.append(f_pipeline(batch))
            targets = torch.cat(targets_list, dim=0)  # [N, S, D]

        for _epoch in range(num_epochs):
            optimiser.zero_grad()
            pred = model(full_dataset)  # [N, S, D]
            # Per-sample MSE weighted by distance to convergence points
            per_sample_mse = ((pred - targets) ** 2).sum(dim=(-1, -2))  # [N]
            loss = (sample_weights * per_sample_mse).mean()
            loss.backward()
            optimiser.step()

        return model


# ======================================================================== #
#  HessianZeroFinder                                                       #
# ======================================================================== #


class HessianZeroFinder:
    """Detect high-loss regions and refine training samples via Hessian analysis.

    Uses the diagonal of the Hessian of the displacement function
    ``g(x) = ‖f(x) − x‖²`` to find inflection points (second-derivative
    zeros).  These inflection points mark transitions in curvature and are
    natural candidates for additional training samples.
    """

    # ------------------------------------------------------------------ #
    #  High-loss region detection                                        #
    # ------------------------------------------------------------------ #

    @staticmethod
    def detect_high_loss_regions(
        per_sample_losses: torch.Tensor,
        threshold_percentile: float = 90.0,
    ) -> torch.Tensor:
        """Return indices of samples whose loss exceeds a percentile threshold.

        Args:
            per_sample_losses: 1-D tensor of per-sample scalar losses ``[N]``.
            threshold_percentile: Percentile (0–100) above which a sample is
                                  deemed *high-loss*.

        Returns:
            1-D ``LongTensor`` of indices into *per_sample_losses*.
        """
        assert per_sample_losses.ndim == 1, (
            f"Expected 1-D loss tensor, got shape {per_sample_losses.shape}"
        )
        threshold = torch.quantile(
            per_sample_losses.float(), threshold_percentile / 100.0
        )
        mask = per_sample_losses >= threshold
        indices = torch.nonzero(mask, as_tuple=False).squeeze(-1)
        return indices

    # ------------------------------------------------------------------ #
    #  Hessian-diagonal computation helpers                               #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _displacement_scalar(
        x: torch.Tensor,
        f_pipeline: FXPipeline,
    ) -> torch.Tensor:
        """Compute g(x) = ‖f(x) − x‖² as a scalar for a *single* sample.

        Args:
            x: Tensor of shape ``[1, S, D]`` with ``requires_grad=True``.
            f_pipeline: The f(X) pipeline.

        Returns:
            Scalar tensor (0-D).
        """
        fx = f_pipeline(x)
        return ((fx - x) ** 2).sum()

    @staticmethod
    @torch.enable_grad()
    def _hessian_diagonal(
        x: torch.Tensor,
        f_pipeline: FXPipeline,
        dim_indices: Optional[List[int]] = None,
    ) -> torch.Tensor:
        """Compute diagonal entries of the Hessian of g(x) = ‖f(x)−x‖².

        Uses double-backward (``torch.autograd.grad`` with
        ``create_graph=True``) for efficiency – only the diagonal is
        computed, avoiding the full O(D²) Hessian.

        Args:
            x:           A *single* sample ``[1, S, D]`` (must have
                         ``requires_grad=True``).
            f_pipeline:  The f(X) pipeline.
            dim_indices: Optional subset of flattened-dimension indices to
                         evaluate.  When ``None``, all dimensions are used.

        Returns:
            Hessian diagonal tensor.  Shape ``[len(dim_indices)]`` if
            *dim_indices* is given, otherwise ``[S * D]``.
        """
        assert x.ndim == 3 and x.size(0) == 1, (
            f"Expected shape [1, S, D], got {x.shape}"
        )
        x = x.detach().clone().requires_grad_(True)

        # Forward: g(x) scalar
        g = HessianZeroFinder._displacement_scalar(x, f_pipeline)

        # First derivative  ∂g/∂x  (flat)
        (grad_g,) = torch.autograd.grad(
            g, x, create_graph=True, retain_graph=True
        )
        grad_flat = grad_g.view(-1)  # [S*D]

        total_dims = grad_flat.numel()
        if dim_indices is None:
            dim_indices_t = list(range(total_dims))
        else:
            dim_indices_t = dim_indices

        hess_diag = torch.zeros(len(dim_indices_t), device=x.device)
        for i, idx in enumerate(dim_indices_t):
            # Second derivative  ∂²g / ∂x_idx²
            (grad2,) = torch.autograd.grad(
                grad_flat[idx],
                x,
                retain_graph=True,
                create_graph=False,
            )
            hess_diag[i] = grad2.view(-1)[idx]

        return hess_diag.detach()

    # ------------------------------------------------------------------ #
    #  Second-derivative zero finding                                     #
    # ------------------------------------------------------------------ #

    @staticmethod
    @torch.enable_grad()
    def find_second_derivative_zeros(
        f_pipeline: FXPipeline,
        x_points: torch.Tensor,
        dim_indices: Optional[List[int]] = None,
        bisection_steps: int = 20,
        perturbation_scale: float = 0.01,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Find zeros of the Hessian diagonal via bisection.

        For each point in *x_points* and each selected dimension the method
        evaluates the Hessian diagonal at two perturbed locations and, if
        they have opposite signs (i.e. a zero crossing exists), refines the
        crossing location via bisection.

        Args:
            f_pipeline:         The f(X) pipeline.
            x_points:           Points to investigate ``[M, S, D]``.
            dim_indices:        Subset of flattened dimensions to check.
                                ``None`` → all.
            bisection_steps:    Number of bisection refinement steps.
            perturbation_scale: Initial perturbation magnitude along each
                                dimension for the sign-change check.

        Returns:
            A tuple ``(zero_points, zero_dims)`` where

            *  ``zero_points`` is ``[Z, S, D]`` – the latent vectors at
               which a Hessian-diagonal zero was found.
            *  ``zero_dims`` is ``[Z]`` – the flattened dimension index
               for each zero point.
        """
        assert x_points.ndim == 3, (
            f"Expected 3-D tensor [M, S, D], got {x_points.shape}"
        )
        M, S, D = x_points.shape
        total_dims = S * D

        if dim_indices is None:
            dim_indices_list = list(range(total_dims))
        else:
            dim_indices_list = list(dim_indices)

        zero_points: List[torch.Tensor] = []
        zero_dims: List[int] = []

        for m in range(M):
            x_single = x_points[m : m + 1]  # [1, S, D]

            for d_idx in dim_indices_list:
                # Create perturbation vector along dimension d_idx
                e_d = torch.zeros(1, S, D, device=x_points.device)
                e_d.view(-1)[d_idx] = 1.0

                x_lo = (x_single - perturbation_scale * e_d).detach().requires_grad_(True)
                x_hi = (x_single + perturbation_scale * e_d).detach().requires_grad_(True)

                h_lo = HessianZeroFinder._hessian_diagonal(
                    x_lo, f_pipeline, dim_indices=[d_idx]
                ).item()
                h_hi = HessianZeroFinder._hessian_diagonal(
                    x_hi, f_pipeline, dim_indices=[d_idx]
                ).item()

                # Check for a sign change (zero crossing)
                if h_lo * h_hi >= 0:
                    continue  # no crossing in this interval

                # Bisection to refine the zero location
                lo_val, hi_val = -perturbation_scale, perturbation_scale
                for _ in range(bisection_steps):
                    mid_val = (lo_val + hi_val) / 2.0
                    x_mid = (x_single + mid_val * e_d).detach().requires_grad_(True)
                    h_mid = HessianZeroFinder._hessian_diagonal(
                        x_mid, f_pipeline, dim_indices=[d_idx]
                    ).item()

                    if h_mid == 0.0:
                        break
                    elif h_lo * h_mid < 0:
                        hi_val = mid_val
                        h_hi = h_mid
                    else:
                        lo_val = mid_val
                        h_lo = h_mid

                # Store the converged zero-crossing point
                x_zero = (x_single + ((lo_val + hi_val) / 2.0) * e_d).detach()
                zero_points.append(x_zero)
                zero_dims.append(d_idx)

        if len(zero_points) == 0:
            return (
                torch.empty(0, S, D, device=x_points.device),
                torch.empty(0, dtype=torch.long, device=x_points.device),
            )

        return (
            torch.cat(zero_points, dim=0),  # [Z, S, D]
            torch.tensor(zero_dims, dtype=torch.long, device=x_points.device),
        )

    # ------------------------------------------------------------------ #
    #  Training-sample refinement                                         #
    # ------------------------------------------------------------------ #

    @staticmethod
    def refine_training_samples(
        zero_points: torch.Tensor,
        original_samples: torch.Tensor,
        jitter_scale: float = 1e-3,
        num_jittered: int = 2,
    ) -> torch.Tensor:
        """Augment training data with samples near Hessian zero crossings.

        For each zero-crossing point several slightly jittered copies are
        created so that the model receives denser supervision around
        inflection regions.

        Args:
            zero_points:      Hessian-zero locations ``[Z, S, D]``.
            original_samples: Original training set ``[N, S, D]``.
            jitter_scale:     Std-dev of Gaussian jitter added to each
                              zero point.
            num_jittered:     Number of jittered copies per zero point.

        Returns:
            Augmented dataset ``[N + Z * (1 + num_jittered), S, D]``.
        """
        assert zero_points.ndim == 3, (
            f"Expected 3-D zero_points [Z, S, D], got {zero_points.shape}"
        )
        assert original_samples.ndim == 3, (
            f"Expected 3-D original_samples [N, S, D], got {original_samples.shape}"
        )

        if zero_points.size(0) == 0:
            return original_samples

        augmented: List[torch.Tensor] = [original_samples, zero_points]
        for _ in range(num_jittered):
            noise = torch.randn_like(zero_points) * jitter_scale
            augmented.append(zero_points + noise)

        return torch.cat(augmented, dim=0)
