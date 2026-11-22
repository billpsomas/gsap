from typing import Optional

import torch
import torch.nn as nn
from torch.nn import functional as F

try:
    import torch.distributed.nn
    from torch import distributed as dist

    has_distributed = True
except ImportError:
    has_distributed = False

try:
    import horovod.torch as hvd
except ImportError:
    hvd = None

import math


def _linear(epoch, start, end, v0, v1):
    if epoch <= start:
        return float(v0)
    if epoch >= end:
        return float(v1)
    t = (epoch - start) / max(1, (end - start))
    return float(v0 + t * (v1 - v0))

def _cosine(epoch, start, end, v0, v1):
    if epoch <= start:
        return float(v0)
    if epoch >= end:
        return float(v1)
    t = (epoch - start) / max(1, (end - start))
    t = 0.5 - 0.5 * math.cos(math.pi * t)  # 0->1
    return float(v0 + t * (v1 - v0))


def gather_features(
        image_features,
        text_features,
        local_loss=False,
        gather_with_grad=False,
        rank=0,
        world_size=1,
        use_horovod=False
):
    assert has_distributed, 'torch.distributed did not import correctly, please use a PyTorch version with support.'
    if use_horovod:
        assert hvd is not None, 'Please install horovod'
        if gather_with_grad:
            all_image_features = hvd.allgather(image_features)
            all_text_features = hvd.allgather(text_features)
        else:
            with torch.no_grad():
                all_image_features = hvd.allgather(image_features)
                all_text_features = hvd.allgather(text_features)
            if not local_loss:
                # ensure grads for local rank when all_* features don't have a gradient
                gathered_image_features = list(all_image_features.chunk(world_size, dim=0))
                gathered_text_features = list(all_text_features.chunk(world_size, dim=0))
                gathered_image_features[rank] = image_features
                gathered_text_features[rank] = text_features
                all_image_features = torch.cat(gathered_image_features, dim=0)
                all_text_features = torch.cat(gathered_text_features, dim=0)
    else:
        # We gather tensors from all gpus
        if gather_with_grad:
            all_image_features = torch.cat(torch.distributed.nn.all_gather(image_features), dim=0)
            all_text_features = torch.cat(torch.distributed.nn.all_gather(text_features), dim=0)
        else:
            gathered_image_features = [torch.zeros_like(image_features) for _ in range(world_size)]
            gathered_text_features = [torch.zeros_like(text_features) for _ in range(world_size)]
            dist.all_gather(gathered_image_features, image_features)
            dist.all_gather(gathered_text_features, text_features)
            if not local_loss:
                # ensure grads for local rank when all_* features don't have a gradient
                gathered_image_features[rank] = image_features
                gathered_text_features[rank] = text_features
            all_image_features = torch.cat(gathered_image_features, dim=0)
            all_text_features = torch.cat(gathered_text_features, dim=0)

    return all_image_features, all_text_features


class ClipLoss(nn.Module):

    def __init__(
            self,
            local_loss=False,
            gather_with_grad=False,
            cache_labels=False,
            rank=0,
            world_size=1,
            use_horovod=False,
    ):
        super().__init__()
        self.local_loss = local_loss
        self.gather_with_grad = gather_with_grad
        self.cache_labels = cache_labels
        self.rank = rank
        self.world_size = world_size
        self.use_horovod = use_horovod

        # cache state
        self.prev_num_logits = 0
        self.labels = {}

    def get_ground_truth(self, device, num_logits) -> torch.Tensor:
        # calculated ground-truth and cache if enabled
        if self.prev_num_logits != num_logits or device not in self.labels:
            labels = torch.arange(num_logits, device=device, dtype=torch.long)
            if self.world_size > 1 and self.local_loss:
                labels = labels + num_logits * self.rank
            if self.cache_labels:
                self.labels[device] = labels
                self.prev_num_logits = num_logits
        else:
            labels = self.labels[device]
        return labels

    def get_logits(self, image_features, text_features, logit_scale, logit_bias=None):
        if self.world_size > 1:
            all_image_features, all_text_features = gather_features(
                image_features,
                text_features,
                local_loss=self.local_loss,
                gather_with_grad=self.gather_with_grad,
                rank=self.rank,
                world_size=self.world_size,
                use_horovod=self.use_horovod,
            )

            if self.local_loss:
                logits_per_image = logit_scale * image_features @ all_text_features.T
                logits_per_text = logit_scale * text_features @ all_image_features.T
            else:
                logits_per_image = logit_scale * all_image_features @ all_text_features.T
                logits_per_text = logits_per_image.T
        else:
            logits_per_image = logit_scale * image_features @ text_features.T
            logits_per_text = logit_scale * text_features @ image_features.T

        if logit_bias is not None:
            logits_per_image += logit_bias
            logits_per_text += logit_bias

        return logits_per_image, logits_per_text

    def forward(
            self,
            image_features,
            text_features,
            logit_scale,
            logit_bias=None,
            output_dict=False,
    ):
        device = image_features.device
        logits_per_image, logits_per_text = self.get_logits(
            image_features,
            text_features,
            logit_scale,
            logit_bias=logit_bias,
        )

        labels = self.get_ground_truth(device, logits_per_image.shape[0])

        total_loss = (
            F.cross_entropy(logits_per_image, labels) +
            F.cross_entropy(logits_per_text, labels)
        ) / 2

        return {"contrastive_loss": total_loss} if output_dict else total_loss


class SGAPLoss(nn.Module):
    """
    SGAP computed on similarity logits.
    Assumes exactly ONE positive per query.

    Modes:
      - mix_modalities=False (default): classic cross-modal CLIP matrix (I->T), positives on diagonal.
      - mix_modalities=True: build a mixed 2N x 2N matrix over concatenated [I, T] embeddings.
          * positives are cross-modal pairs:
              image i -> text i
              text i  -> image i
          * self-matches (diagonal) are masked out.
          * negative drop happens "per modality block" (ii, it, ti, tt), i.e. we drop/keep negatives
            independently for each block, then concatenate kept negatives with all positives.
    """

    def __init__(
        self,
        tau: float = 1e-3,
        local_loss: bool = False,
        gather_with_grad: bool = False,
        rank: int = 0,
        world_size: int = 1,
        use_horovod: bool = False,
        # negative dropping:
        drop: float = 0.95,              # fraction of negatives to DROP
        drop_easy: bool = True,          # keep hardest negatives (top logits) if True, else random
        min_keep_neg: int = 1,           # at least this many negatives kept (if any exist)
        # NEW:
        mix_modalities: bool = False,    # when True, build mixed 2N x 2N matrix and do block-wise drop
        chunk: int = 0,                  # >0: memory-efficient chunked+checkpointed SGAP
        scale_mode: str = "learned",     # learned | detach | raw
        force_fp32: bool = False,        # compute the AP surrogate in fp32 regardless of autocast dtype
        force_fp32_matmul: bool = False,  # run the similarity MATMUL in fp32 (fixes bf16 score ties)
        per_query: bool = False,          # rank per query (MoCo-style) instead of flatten-global
        tau_ref: float = 0.0,            # >0 enables gradient-scale compensation (0 = off, legacy)
        tau_ref_power: float = 0.73,     # measured exponent; geometry-dependent (0.73 @ gallery ~1024)
        shard: bool = False,              # split the positives' rank terms across ranks (exact, see _sgap_sharded)
        agg: str = "ap",                  # ap: 1 - mean(prec) | logmean: -mean(log prec) | logap: -log(mean prec) | boxcox
        tau_start: float = 0.0,           # >0: soft-to-sharp tau warmup, cosine from tau_start down to tau ...
        tau_warmup_steps: int = 0,        # ... over this many optimizer steps (driven by set_step), then hold
        gamma: float = 0.0,               # boxcox: (1 - mean prec^gamma)/gamma; 0 = logmean, 1 = ap
        gamma_ramp: tuple = (0, 0),       # boxcox: linear ramp of gamma from `gamma` to 1 between these steps (0,0 = fixed)
        per_query_weight: float = 0.0,    # >0: add this times the symmetric per-query (row + column) loss to the global one
        scope: str = "global",            # global: rank each positive against the whole batch | query: its row and column only (= per_query)
        kernel: str = "sigmoid",          # sigmoid: sigma((s_q - s_p)/tau) on raw cosines | exp: exp(s_q - s_p) on the scaled logits (InfoNCE's kernel)
        pos_mode: str = "include",        # global scope: include the other positives in the rank (AP structure) | exclude: rank vs negatives only
    ):
        super().__init__()
        self.tau = float(tau)
        assert agg in ("ap", "logmean", "logap", "boxcox", "pow"), agg
        assert agg != "pow" or float(gamma) > 0, "agg pow (PNP-Dq) needs gamma = alpha > 0"
        assert scope in ("global", "query") and kernel in ("sigmoid", "exp") and pos_mode in ("include", "exclude"), (scope, kernel, pos_mode)
        self.scope = "query" if (per_query or scope == "query") else "global"
        self.kernel = str(kernel)
        self.pos_mode = str(pos_mode)
        self.agg = str(agg)
        self.gamma0 = float(gamma)
        self.gamma = float(gamma)
        self.gamma_ramp = (int(gamma_ramp[0]), int(gamma_ramp[1]))
        self.per_query_weight = float(per_query_weight)
        self.tau_end = float(tau)
        self.tau_start = float(tau_start)
        self.tau_warmup_steps = int(tau_warmup_steps)
        self._step = 0
        self.local_loss = bool(local_loss)
        self.gather_with_grad = bool(gather_with_grad)
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.use_horovod = bool(use_horovod)

        self.drop = float(drop)
        self.drop_easy = bool(drop_easy)
        self.min_keep_neg = int(min_keep_neg)

        self.mix_modalities = bool(mix_modalities)
        self.chunk = int(chunk)
        self.scale_mode = str(scale_mode)
        self.force_fp32 = bool(force_fp32)
        self.force_fp32_matmul = bool(force_fp32_matmul)
        self.per_query = self.scope == "query"
        self.tau_ref = float(tau_ref)
        self.tau_ref_power = float(tau_ref_power)
        self.shard = bool(shard)

    @staticmethod
    def _tau_sigmoid(x, tau: float):
        return torch.sigmoid((x / tau).clamp(-50, 50))

    def set_step(self, step: int):
        """Soft-to-sharp tau warmup: at random init the score spread (~1/sqrt(d)) exceeds tau, so the
        gradient of the sharp surrogate is incoherent across batches (measured 0.13 at tau 0.02 vs 0.82
        at tau 0.1 after one epoch). Start soft and anneal (cosine) to the final tau over tau_warmup_steps.
        Called by the train loop with the global optimizer step; a no-op unless tau_start > 0."""
        self._step = int(step)
        if self.tau_start > 0.0 and self.tau_warmup_steps > 0:
            self.tau = _cosine(self._step, 0, self.tau_warmup_steps, self.tau_start, self.tau_end)
        a, b = self.gamma_ramp
        if self.agg == "boxcox" and b > a:
            # gamma: gamma0 (log-precision when 0) -> 1 (plain AP), linearly between steps a and b
            self.gamma = _linear(self._step, a, b, self.gamma0, 1.0)

    # ------------------------
    # cross-modal logits (old)
    # ------------------------
    def get_logits(self, image_features, text_features, logit_scale, logit_bias=None):
        """Dispatch: optionally compute the whole similarity matmul in true fp32.

        bf16 autocast quantises the matmul output to ~8 mantissa bits, which
        collapses distinct scores into ties (measured: 2635 distinct values vs
        261529 in fp32). A ranking loss reads ties as sigmoid(0)=0.5, i.e. total
        ambiguity, so casting AFTER the matmul cannot undo the damage -- autocast
        has to be switched off around it.
        """
        if not self.force_fp32_matmul:
            return self._get_logits_impl(image_features, text_features, logit_scale, logit_bias)
        dev = image_features.device.type
        with torch.autocast(device_type=dev, enabled=False):
            return self._get_logits_impl(
                image_features.float(),
                text_features.float(),
                logit_scale.float() if torch.is_tensor(logit_scale) else logit_scale,
                logit_bias.float() if torch.is_tensor(logit_bias) else logit_bias,
            )

    def _get_logits_impl(self, image_features, text_features, logit_scale, logit_bias=None):
        # Decouple SGAP from the learned temperature (see --sgap-scale-mode).
        # Only SGAP is affected; an auxiliary InfoNCE keeps the learned scale.
        if self.scale_mode in ("detach", "raw") and torch.is_tensor(logit_scale):
            # `+ 0.0 * logit_scale` keeps the parameter in the autograd graph with a
            # zero gradient. Without it, pure SGAP leaves logit_scale unused and DDP
            # aborts on the second iteration (it only survives when an auxiliary
            # InfoNCE term still consumes the scale).
            zero = 0.0 * logit_scale
            if self.scale_mode == "detach":
                logit_scale = logit_scale.detach() + zero
            else:
                logit_scale = torch.ones_like(logit_scale) + zero
        elif self.scale_mode == "raw":
            logit_scale = 1.0

        if self.world_size > 1:
            all_image_features, all_text_features = gather_features(
                image_features,
                text_features,
                local_loss=self.local_loss,
                gather_with_grad=self.gather_with_grad,
                rank=self.rank,
                world_size=self.world_size,
                use_horovod=self.use_horovod,
            )

            if self.local_loss:
                logits_per_image = logit_scale * (image_features @ all_text_features.T)   # [B, B*W]
                logits_per_text  = logit_scale * (text_features  @ all_image_features.T) # [B, B*W]
            else:
                if self.kernel == "exp" and torch.is_tensor(logit_scale):
                    # ClipLoss op order (scale the features, then matmul): the InfoNCE cell is bit-identical under bf16 autocast
                    logits_per_image = (logit_scale * all_image_features) @ all_text_features.T
                else:
                    logits_per_image = logit_scale * (all_image_features @ all_text_features.T)  # [BW, BW]
                logits_per_text  = logits_per_image.T
        else:
            if self.kernel == "exp" and torch.is_tensor(logit_scale):
                logits_per_image = (logit_scale * image_features) @ text_features.T
                logits_per_text  = (logit_scale * text_features) @ image_features.T
            else:
                logits_per_image = logit_scale * (image_features @ text_features.T)
                logits_per_text  = logit_scale * (text_features  @ image_features.T)

        if logit_bias is not None:
            logits_per_image = logits_per_image + logit_bias
            logits_per_text  = logits_per_text  + logit_bias

        return logits_per_image, logits_per_text

    # ------------------------
    # mixed 2N x 2N logits
    # ------------------------
    def get_logits_mixed(self, image_features, text_features, logit_scale, logit_bias=None):
        """
        Returns:
          logits: [2N, 2N] where N = global batch (gathered) size
          N: int
        """
        if self.world_size > 1:
            # For mixed mode, we strongly recommend global gather to define clean cross-modal pairs
            # across the whole gathered set.
            all_image_features, all_text_features = gather_features(
                image_features,
                text_features,
                local_loss=False,  # force global here
                gather_with_grad=self.gather_with_grad,
                rank=self.rank,
                world_size=self.world_size,
                use_horovod=self.use_horovod,
            )
        else:
            all_image_features, all_text_features = image_features, text_features

        Z = torch.cat([all_image_features, all_text_features], dim=0)  # [2N, d]
        logits = logit_scale * (Z @ Z.T)                               # [2N, 2N]

        if logit_bias is not None:
            logits = logits + logit_bias

        # remove self-matches entirely
        eye = torch.eye(logits.size(0), device=logits.device, dtype=torch.bool)
        logits = logits.masked_fill(eye, -torch.finfo(logits.dtype).max)

        return logits, all_image_features.shape[0]

    # ------------------------
    # drop helpers
    # ------------------------
    def _keep_some_negatives(self, neg_scores: torch.Tensor, drop: float) -> torch.Tensor:
        """
        Input: neg_scores [M]
        Output: kept_neg_scores [keep_k]
        """
        M = neg_scores.numel()
        if M == 0:
            return neg_scores

        if drop <= 0.0:
            return neg_scores

        keep_k = M - int(M * drop)
        keep_k = max(self.min_keep_neg, keep_k)
        keep_k = min(M, keep_k)

        if keep_k == M:
            return neg_scores

        if self.drop_easy:
            if self._shard_active():
                # Sharding needs every rank to rank against the SAME negatives: select on detached scores,
                # take rank 0's selection, and gather each rank's own (grad-carrying) scores at those indices.
                idx = torch.topk(neg_scores.detach(), k=keep_k, largest=True, sorted=False).indices
                torch.distributed.broadcast(idx, src=0)
                return neg_scores[idx]
            return torch.topk(neg_scores, k=keep_k, largest=True, sorted=False).values
        else:
            perm = torch.randperm(M, device=neg_scores.device)
            return neg_scores[perm[:keep_k]]

    def _apply_negative_drop_flatten(
        self,
        scores: torch.Tensor,      # [N]
        pos_flat: torch.Tensor,    # [Q]
        drop: float,
    ):
        """
        Old: single global drop on flattened vector.
        """
        device = scores.device
        dtype = scores.dtype

        N = scores.numel()
        Q = pos_flat.numel()

        if drop <= 0.0:
            target = torch.zeros(N, device=device, dtype=dtype)
            target[pos_flat] = 1.0
            return scores, target, pos_flat

        neg_mask = torch.ones(N, device=device, dtype=torch.bool)
        neg_mask[pos_flat] = False
        neg_scores = scores[neg_mask]
        M = neg_scores.numel()

        if M == 0:
            scores_pos = scores[pos_flat]
            target = torch.ones_like(scores_pos, dtype=dtype)
            pos_sub = torch.arange(Q, device=device, dtype=torch.long)
            return scores_pos, target, pos_sub

        kept_neg = self._keep_some_negatives(neg_scores, drop)

        pos_scores = scores[pos_flat]
        scores_sub = torch.cat([pos_scores, kept_neg], dim=0)

        target_sub = torch.zeros(scores_sub.numel(), device=device, dtype=dtype)
        target_sub[:Q] = 1.0

        pos_sub = torch.arange(Q, device=device, dtype=torch.long)
        return scores_sub, target_sub, pos_sub

    def _apply_negative_drop_mixed_blocks(
        self,
        logits: torch.Tensor,   # [2N, 2N]
        pos_idx: torch.Tensor,  # [2N]
        N: int,
        drop: float,
    ):
        """
        Block-wise drop for mixed mode.

        Blocks (rows x cols):
          - ii: rows [0:N],   cols [0:N]
          - it: rows [0:N],   cols [N:2N]
          - ti: rows [N:2N],  cols [0:N]
          - tt: rows [N:2N],  cols [N:2N]

        We keep ALL positives (one per row, cross-modal), and drop/keep negatives
        independently *per block* (hardest or random based on drop_easy).
        """
        device = logits.device
        dtype = logits.dtype
        Q = logits.shape[0]
        assert Q == 2 * N, "Expected logits to be [2N, 2N] in mixed mode."

        # boolean mask for positives in the full matrix
        rows = torch.arange(Q, device=device, dtype=torch.long)
        pos_mask = torch.zeros_like(logits, dtype=torch.bool)
        pos_mask[rows, pos_idx] = True

        # flatten positives first (preserve 'one-positive-per-row' list)
        pos_scores = logits[rows, pos_idx]         # [Q]
        target_pos = torch.ones(Q, device=device, dtype=dtype)
        pos_sub = torch.arange(Q, device=device, dtype=torch.long)  # positives are 0..Q-1 in scores_sub

        kept_negs = []

        # helper to process each block
        def process_block(r0, r1, c0, c1):
            block = logits[r0:r1, c0:c1]                      # [Rb, Cb]
            block_pos = pos_mask[r0:r1, c0:c1]                # [Rb, Cb]
            neg_scores = block[~block_pos]                    # [M]
            if neg_scores.numel() == 0:
                return
            kept = self._keep_some_negatives(neg_scores, drop)
            if kept.numel() > 0:
                kept_negs.append(kept)

        # ii block (self-matches already -1e9 on diagonal; still treat as negatives except positives mask)
        process_block(0,   N,   0,   N)
        # it block
        process_block(0,   N,   N,   2*N)
        # ti block
        process_block(N,   2*N, 0,   N)
        # tt block
        process_block(N,   2*N, N,   2*N)

        if len(kept_negs) > 0:
            neg_scores_kept = torch.cat(kept_negs, dim=0)
            scores_sub = torch.cat([pos_scores, neg_scores_kept], dim=0)
            target_sub = torch.cat([target_pos, torch.zeros_like(neg_scores_kept, dtype=dtype)], dim=0)
        else:
            scores_sub = pos_scores
            target_sub = target_pos

        return scores_sub, target_sub, pos_sub

    # ------------------------
    # SGAP core
    # ------------------------
    def _sgap_from_scores_targets(self, scores_sub: torch.Tensor, target_sub: torch.Tensor, pos_sub: torch.Tensor):
        # Sharding is exact only when every rank sees the same score vector: global logits
        # (no --local-loss) and no random negative dropping.
        # Random negative dropping differs per rank, so it stays unsharded; hardest-negative dropping
        # (drop_easy) is made identical across ranks in _keep_some_negatives.
        if self._shard_active() and (self.drop <= 0.0 or self.drop_easy):
            return self._sgap_sharded(scores_sub, target_sub, pos_sub)
        return self._sgap_core(scores_sub, target_sub, pos_sub)

    def _shard_active(self) -> bool:
        return self.shard and self.world_size > 1 and not self.local_loss

    def _sgap_sharded(self, scores_sub: torch.Tensor, target_sub: torch.Tensor, pos_sub: torch.Tensor):
        """
        Exact sharding of the flatten-global SGAP.

        Every objective here is a function of the SUM over positives of a per-positive gain g_p(S)
        (precision, or log precision): L = reduce(sum_p g_p). Every rank already holds the full score
        vector S, so rank r evaluates only its slice P_r of the positives and returns a loss whose
        gradient, averaged by DDP over the W ranks, equals the full-batch gradient:

            ap / logmean (linear in the sum):  L_r = reduce(W * sum_{p in P_r} g_p)
            logap (-log of the mean):          L_r = -(W/Q) * sum_{p in P_r} g_p / mean_full(g)   (mean detached)

        With gather_with_grad the all_gather backward sums every rank's dL_r/dx into the rank that
        owns x, and DDP then averages parameter gradients over W ranks, so the update equals the
        full-batch gradient -- the same as the unsharded path, at 1/W of the O(Q * |S|) cost.
        The returned VALUE is the full-batch loss (all-reduced, no grad) for logging.
        """
        W, Q = self.world_size, pos_sub.numel()
        mine = torch.tensor_split(pos_sub, W)[self.rank]
        if mine.numel() > 0:
            part = self._gain_sum(scores_sub, target_sub, mine)       # this shard's sum of gains
        else:
            part = scores_sub.sum() * 0.0
        with torch.no_grad():
            tot = part.detach().float().clone()
            torch.distributed.all_reduce(tot)
        if self.agg == "logap":
            loss_r = -(W / Q) * part / (tot / Q).clamp_min(1e-12).to(part.dtype)
        else:
            loss_r = self._reduce(W * part, Q)
        full = self._reduce(tot, Q)
        return loss_r + (full.to(loss_r.dtype) - loss_r.detach())

    def _gain(self, rank_pos, rank_all):
        """Per-positive gain whose mean defines the objective: precision at the positive's soft rank,
        or its log. The log keeps pulling badly ranked positives (weight ~1/rank instead of ~1/rank^2),
        the way InfoNCE's per-row -log p does; AP itself freezes the tail out."""
        prec = rank_pos / rank_all
        if self.agg == "logmean" or (self.agg == "boxcox" and self.gamma < 1e-2):
            return torch.log(prec.float().clamp_min(1e-12))
        if self.agg in ("boxcox", "pow"):
            return prec.float().clamp_min(1e-12).pow(self.gamma)     # fp32: (1 - mean)/gamma amplifies rounding by 1/gamma
        return prec

    def _reduce(self, gain_sum, Q):
        """Objective from the sum of gains over Q positives."""
        if self.agg in ("ap", "pow"):
            return 1.0 - gain_sum / Q                                  # pow: gain = prec^gamma, so PNP-Dq 1 - mean prec^alpha
        if self.agg == "logmean" or (self.agg == "boxcox" and self.gamma < 1e-2):
            return -gain_sum / Q
        if self.agg == "boxcox":
            return (1.0 - gain_sum / Q) / self.gamma                    # Box-Cox family: gamma 1 = ap, gamma -> 0 = logmean
        return -torch.log((gain_sum / Q).clamp_min(1e-12))            # logap

    def _sgap_core(self, scores_sub: torch.Tensor, target_sub: torch.Tensor, pos_sub: torch.Tensor):
        """
        Compute the SGAP objective given:
          - scores_sub: [M]
          - target_sub: [M] (1 for positives, 0 for negatives)
          - pos_sub: indices of positives in scores_sub
        """
        return self._reduce(self._gain_sum(scores_sub, target_sub, pos_sub), pos_sub.numel())

    def _gain_sum(self, scores_sub: torch.Tensor, target_sub: torch.Tensor, pos_sub: torch.Tensor):
        """Sum over the given positives of the per-positive gain (reference loop, or chunked+checkpointed)."""
        if self.chunk and self.chunk > 0:
            return self._gain_sum_chunked(scores_sub, target_sub, pos_sub)

        tot = 0.0
        for p in pos_sub:
            sig = self._tau_sigmoid(scores_sub - scores_sub[p], self.tau)

            # force self-compare to 1 (instead of 0.5)
            eye = torch.zeros_like(sig)
            eye[p] = 1.0
            sig = sig * (1 - eye) + eye

            if self.pos_mode == "exclude":
                rank_all = 1.0 + (sig * (1.0 - target_sub)).sum()       # 1 + R^-: the positive against the negatives only
                rank_pos = torch.ones_like(rank_all)
            else:
                rank_all = sig.sum()
                rank_pos = (sig * target_sub).sum()
            tot = tot + self._gain(rank_pos, rank_all)
        return tot

    def _gain_sum_chunked(self, scores_sub, target_sub, pos_sub):
        """
        Vectorised + gradient-checkpointed equivalent of the loop above.

        Peak memory goes from O(Q*M) to O(chunk*M), which is what makes the
        CTU global batch (2304) fit on a 64 GiB MI250X GCD.

        Equivalence note: the reference loop forces the self-comparison from
        sigmoid(0)=0.5 up to 1.0 with an explicit `eye` tensor. Position p is
        itself a positive, so that is exactly "+0.5 to rank_all AND +0.5 to
        rank_pos" -- reproduced by the constant terms below, with no scatter.
        """
        from torch.utils.checkpoint import checkpoint

        def block(sc, tg, ix):
            sig = self._tau_sigmoid(sc.unsqueeze(0) - sc[ix].unsqueeze(1), self.tau)  # [C, M]
            if self.pos_mode == "exclude":
                rank_all = 1.0 + (sig * (1.0 - tg).unsqueeze(0)).sum(dim=1)   # 1 + R^-; self and other positives are not negatives
                rank_pos = torch.ones_like(rank_all)
            else:
                rank_all = sig.sum(dim=1) + 0.5
                rank_pos = (sig * tg.unsqueeze(0)).sum(dim=1) + 0.5
            return self._gain(rank_pos, rank_all).sum()

        Q = pos_sub.numel()
        tot = 0.0
        use_ckpt = torch.is_grad_enabled() and scores_sub.requires_grad
        for s in range(0, Q, self.chunk):
            ix = pos_sub[s : s + self.chunk]
            if use_ckpt:
                tot = tot + checkpoint(block, scores_sub, target_sub, ix, use_reentrant=False)
            else:
                tot = tot + block(scores_sub, target_sub, ix)
        return tot

    def _gain_from_logprec(self, logprec):
        """Per-positive gain from log precision (<= 0); the exp-kernel cells live in the log domain for stability."""
        if self.agg == "logmean" or (self.agg == "boxcox" and self.gamma < 1e-2):
            return logprec
        if self.agg in ("boxcox", "pow"):
            return torch.exp(self.gamma * logprec)
        return torch.exp(logprec)                                        # ap and logap use the precision itself

    def _per_query_exp(self, logits: torch.Tensor, pos_idx: torch.Tensor) -> torch.Tensor:
        """Query scope with InfoNCE's kernel on the scaled logits: R_q = sum_j exp(s_qj - s_qq) (self term 1), so
        prec_q = 1/R_q is the softmax probability of the positive and log R_q = logsumexp_j s_qj - s_qq.
        logmean is exactly cross-entropy (InfoNCE); ap is 1 - mean softmax probability."""
        if self.agg == "logmean":
            # literally the InfoNCE op on the same logits (F.cross_entropy, autocast and all), so the C1 cell is ClipLoss to the bit
            return F.cross_entropy(logits, pos_idx)
        S = logits.float()
        logprec = F.log_softmax(S, dim=1).gather(1, pos_idx.view(-1, 1)).squeeze(1)   # -log R_q <= 0
        return self._reduce(self._gain_from_logprec(logprec).sum(), S.shape[0])

    def _global_exp(self, logits: torch.Tensor, pos_idx: torch.Tensor) -> torch.Tensor:
        """Global scope with the exp kernel. The kernel factorises, so the O(N^3) ranking collapses to O(N^2):
        exclude: R_p = 1 + exp(-s_p) Z_neg,  log prec_p = -softplus(lse_neg - s_p)  (SigLIP's positive term against a
                 data-driven threshold, the soft max of all negatives of the batch);
        include: prec_p = Z_P / Z_all for every positive,  log prec = -softplus(lse_neg - lse_pos)  (SGALP with InfoNCE's kernel)."""
        assert not (self.world_size > 1 and self.local_loss), "global exp cells need the full gathered logits"
        S = logits.float()
        Q, K = S.shape
        pos = S.gather(1, pos_idx.view(-1, 1)).squeeze(1)
        if self.pos_mode == "exclude":
            pos_mask = F.one_hot(pos_idx, num_classes=K).to(torch.bool)
            lse_neg = torch.logsumexp(S.masked_fill(pos_mask, float("-inf")).reshape(-1), dim=0)
            logprec = -F.softplus(lse_neg - pos)
        else:
            # Z_all = Z_P + Z_neg, so log(Z_P / Z_all) = -softplus(lse_neg - lse_pos): no fp32 cancellation once the positives dominate
            pos_mask = F.one_hot(pos_idx, num_classes=K).to(torch.bool)
            lse_neg = torch.logsumexp(S.masked_fill(pos_mask, float("-inf")).reshape(-1), dim=0)
            logprec = (-F.softplus(lse_neg - torch.logsumexp(pos, dim=0))).expand(Q)
        return self._reduce(self._gain_from_logprec(logprec).sum(), Q)

    def _sgap_per_query_one_positive(self, logits: torch.Tensor, pos_idx: torch.Tensor) -> torch.Tensor:
        """
        Per-query soft-AP: loss = 1 - mean_q( 1 / soft_rank(positive_q) ).

        One positive per query, so AP == 1/rank and no flattening is needed.
        O(Q*K) memory and compute, against O(Q * (Q*K)) for the flatten-global
        path -- this is the formulation Giorgos's MoCo SGAP trains from scratch with.
        """
        Q, K = logits.shape
        pos_scores = logits.gather(1, pos_idx.view(-1, 1)).squeeze(1)      # [Q]
        sig = self._tau_sigmoid(logits - pos_scores[:, None], self.tau)    # [Q, K]
        # force the self-comparison from sigmoid(0)=0.5 to 1, without an in-place scatter
        pos_sig = sig.gather(1, pos_idx[:, None])                          # [Q, 1]
        sig = sig + (1.0 - pos_sig) * F.one_hot(pos_idx, num_classes=K).to(sig.dtype)
        soft_rank = sig.sum(dim=1)                                         # [Q]
        # one positive per query: precision at its rank is 1/rank, so the same aggregation as the global
        # path applies (ap: 1 - mean 1/rank; logmean: mean log rank, i.e. InfoNCE with a sigmoid kernel)
        gain = self._gain(torch.ones_like(soft_rank), soft_rank)
        return self._reduce(gain.sum(), Q)

    def _sgap_per_query_sym(self, logits_per_image, logits_per_text, pos_idx):
        """Per-query loss over rows (image queries) and columns (text queries), averaged."""
        return 0.5 * (self._sgap_per_query_one_positive(logits_per_image, pos_idx)
                      + self._sgap_per_query_one_positive(logits_per_text, pos_idx))

    def _sgap_flatten_global_one_positive(self, logits: torch.Tensor, pos_idx: torch.Tensor) -> torch.Tensor:
        """
        Old cross-modal flatten-global SGAP (single global drop).
        logits: [Q, K]
        pos_idx: [Q]
        """
        Q, K = logits.shape
        device = logits.device

        scores = logits.reshape(-1)
        rows = torch.arange(Q, device=device, dtype=torch.long)
        pos_flat = rows * K + pos_idx

        scores_sub, target_sub, pos_sub = self._apply_negative_drop_flatten(
            scores=scores, pos_flat=pos_flat, drop=self.drop
        )
        return self._sgap_from_scores_targets(scores_sub, target_sub, pos_sub)

    def _compensate_tau(self, loss):
        """
        Every gradient through tau_sigmoid carries a 1/tau factor, so a bare tau
        sweep changes the effective step size as well as the surrogate sharpness
        and measures the two superimposed. InfoNCE cancels this with its trailing
        * (2*T); SGAP has no counterpart. Rescaling by (tau/tau_ref)**power puts
        every tau back on tau_ref's step size. At tau == tau_ref the factor is
        exactly 1.0, so runs at the production tau stay bit-identical.
        The exponent is NOT 1: the width of the sigmoid's active window also
        grows with tau and partly cancels the 1/tau prefactor. It is geometry
        dependent -- measured by Giorgos as 0.597 @ gallery 256, 0.73 @ 1024,
        0.853 @ 4096. Our per-row gallery is the global batch (1152 -> ~0.73).
        """
        if self.tau_ref > 0.0:
            loss = loss * (self.tau / self.tau_ref) ** self.tau_ref_power
        return loss

    # ------------------------
    # forward
    # ------------------------
    def forward(self, image_features, text_features, logit_scale, logit_bias=None, output_dict=False):
        device = image_features.device

        if not self.mix_modalities:
            # ===== original cross-modal path =====
            logits_per_image, logits_per_text = self.get_logits(
                image_features, text_features, logit_scale, logit_bias=logit_bias
            )
            if self.force_fp32:
                # Under bf16 autocast the logits carry only 8 mantissa bits, so at
                # |logit| ~100 neighbouring scores are 0.5 apart -- comparable to the
                # margins this ranking loss is built from. Do the AP surrogate in fp32.
                logits_per_image = logits_per_image.float()
                logits_per_text = logits_per_text.float()

            # determine diagonal positives depending on local/global mode
            if self.world_size > 1 and self.local_loss:
                B = image_features.shape[0]
                pos_idx = torch.arange(B, device=device, dtype=torch.long) + B * self.rank
            else:
                Q = logits_per_image.shape[0]
                pos_idx = torch.arange(Q, device=device, dtype=torch.long)

            if self.kernel == "exp":
                # InfoNCE's kernel on the scaled logits (learned temperature); closed forms, O(N^2), nothing to shard
                if self.per_query:
                    loss = 0.5 * (self._per_query_exp(logits_per_image, pos_idx) + self._per_query_exp(logits_per_text, pos_idx))
                else:
                    loss = self._global_exp(logits_per_image, pos_idx)
            elif self.per_query:
                loss = self._sgap_per_query_sym(logits_per_image, logits_per_text, pos_idx)
            else:
                loss = self._sgap_flatten_global_one_positive(logits_per_image, pos_idx)
                if self.per_query_weight > 0.0:
                    loss = loss + self.per_query_weight * self._sgap_per_query_sym(logits_per_image, logits_per_text, pos_idx)
            loss = self._compensate_tau(loss)
            return {"contrastive_loss": loss} if output_dict else loss

        # ===== mixed-modalities path (2N x 2N) with block-wise drop =====
        logits, N = self.get_logits_mixed(image_features, text_features, logit_scale, logit_bias=logit_bias)
        if self.force_fp32:
            logits = logits.float()
        Q = logits.shape[0]  # 2N

        # positives: cross-modal pairs
        # rows 0..N-1 are images, rows N..2N-1 are texts
        pos_idx = torch.empty(Q, device=device, dtype=torch.long)
        pos_idx[:N] = torch.arange(N, device=device, dtype=torch.long) + N  # image_i -> text_i
        pos_idx[N:] = torch.arange(N, device=device, dtype=torch.long)      # text_i  -> image_i

        # block-wise negative drop, then SGAP
        scores_sub, target_sub, pos_sub = self._apply_negative_drop_mixed_blocks(
            logits=logits, pos_idx=pos_idx, N=N, drop=self.drop
        )
        loss = self._sgap_from_scores_targets(scores_sub, target_sub, pos_sub)
        loss = self._compensate_tau(loss)

        return {"contrastive_loss": loss} if output_dict else loss


class SGAPLossCrossModal(nn.Module):
    """
    SGAP computed on similarity logits.
    Assumes exactly ONE positive per query (CLIP diagonal).

    Adds optional negative dropping on the FLATTEN-GLOBAL variant:
    - keep all positives
    - keep only a fraction of hardest negatives (highest logits) globally
    """

    def __init__(
        self,
        tau: float = 1e-3,
        local_loss: bool = False,
        gather_with_grad: bool = False,
        rank: int = 0,
        world_size: int = 1,
        use_horovod: bool = False,
        # NEW:
        drop: float = 0.95,              # fraction of negatives to DROP (e.g., 0.95 drops 95%)
        drop_easy: bool = True,         # keep hardest (top logits) negatives; if False keep random negatives
        min_keep_neg: int = 1,          # at least this many negatives kept (if any exist)
    ):
        super().__init__()
        self.tau = tau
        self.local_loss = local_loss
        self.gather_with_grad = gather_with_grad
        self.rank = rank
        self.world_size = world_size
        self.use_horovod = use_horovod

        self.drop = float(drop)
        self.drop_easy = bool(drop_easy)
        self.min_keep_neg = int(min_keep_neg)

    @staticmethod
    def _tau_sigmoid(x, tau: float):
        return torch.sigmoid((x / tau).clamp(-50, 50))

    def get_logits(self, image_features, text_features, logit_scale, logit_bias=None):
        if self.world_size > 1:
            all_image_features, all_text_features = gather_features(
                image_features,
                text_features,
                local_loss=self.local_loss,
                gather_with_grad=self.gather_with_grad,
                rank=self.rank,
                world_size=self.world_size,
                use_horovod=self.use_horovod,
            )

            if self.local_loss:
                logits_per_image = logit_scale * (image_features @ all_text_features.T)  # [B, B*W]
                logits_per_text  = logit_scale * (text_features  @ all_image_features.T) # [B, B*W]
            else:
                logits_per_image = logit_scale * (all_image_features @ all_text_features.T)  # [BW, BW]
                logits_per_text  = logits_per_image.T
        else:
            logits_per_image = logit_scale * (image_features @ text_features.T)
            logits_per_text  = logit_scale * (text_features  @ image_features.T)

        if logit_bias is not None:
            logits_per_image = logits_per_image + logit_bias
            logits_per_text  = logits_per_text  + logit_bias

        return logits_per_image, logits_per_text

    def _apply_negative_drop_flatten(
        self,
        scores: torch.Tensor,      # [N]
        pos_flat: torch.Tensor,    # [Q] indices into scores
        drop: float,
    ):
        """
        Returns reduced (scores_sub, target_sub, pos_sub_idx) where:
        - all positives are kept
        - only a subset of negatives is kept, either hardest (top logits) or random
        """
        device = scores.device
        dtype = scores.dtype

        N = scores.numel()
        Q = pos_flat.numel()

        if drop <= 0.0:
            # keep everything
            target = torch.zeros(N, device=device, dtype=dtype)
            target[pos_flat] = 1.0
            return scores, target, pos_flat

        # build negative mask
        neg_mask = torch.ones(N, device=device, dtype=torch.bool)
        neg_mask[pos_flat] = False
        neg_scores = scores[neg_mask]  # [M]
        M = neg_scores.numel()

        if M == 0:
            # no negatives at all (degenerate)
            scores_pos = scores[pos_flat]
            target = torch.ones_like(scores_pos, dtype=dtype)
            pos_sub = torch.arange(Q, device=device, dtype=torch.long)
            return scores_pos, target, pos_sub

        # how many negatives to KEEP
        # SGAPDrop logic: keep_k = M - int(M * drop)
        keep_k = M - int(M * drop)
        keep_k = max(self.min_keep_neg, keep_k)
        keep_k = min(M, keep_k)

        if keep_k == M:
            # nothing effectively dropped
            target = torch.zeros(N, device=device, dtype=dtype)
            target[pos_flat] = 1.0
            return scores, target, pos_flat

        if self.drop_easy:
            # keep hardest negatives (largest logits)
            kept_neg = torch.topk(neg_scores, k=keep_k, largest=True, sorted=False).values
        else:
            # keep random negatives (uniform)
            perm = torch.randperm(M, device=device)
            kept_neg = neg_scores[perm[:keep_k]]

        # concatenate: positives first, then kept negatives
        pos_scores = scores[pos_flat]  # [Q]
        scores_sub = torch.cat([pos_scores, kept_neg], dim=0)  # [Q + keep_k]

        # target: positives are first Q entries
        target_sub = torch.zeros(scores_sub.numel(), device=device, dtype=dtype)
        target_sub[:Q] = 1.0

        # positions of positives in the new vector are 0..Q-1
        pos_sub = torch.arange(Q, device=device, dtype=torch.long)

        return scores_sub, target_sub, pos_sub

    def _sgap_flatten_global_one_positive(self, logits: torch.Tensor, pos_idx: torch.Tensor) -> torch.Tensor:
        """
        Flatten-global SGAP with optional negative-drop.
        logits: [Q, K]
        pos_idx: [Q] index of the positive column for each query row.
        """
        Q, K = logits.shape
        device = logits.device

        # Flatten scores [N]
        scores = logits.reshape(-1)
        N = scores.numel()

        # Positive positions in flattened vector: p_q = q*K + pos_idx[q]
        rows = torch.arange(Q, device=device, dtype=torch.long)
        pos_flat = rows * K + pos_idx  # [Q]

        # Apply negative drop on flattened scores
        scores_sub, target_sub, pos_sub = self._apply_negative_drop_flatten(
            scores=scores,
            pos_flat=pos_flat,
            drop=self.drop,
        )

        # Compute SGAP over the reduced vector
        gap = 0.0
        # Loop over positives (Q times)
        for p in pos_sub:
            sig = self._tau_sigmoid(scores_sub - scores_sub[p], self.tau)  # [N_sub]

            # force self-compare to 1 (instead of 0.5)
            eye = torch.zeros_like(sig)
            eye[p] = 1.0
            sig = sig * (1 - eye) + eye

            rank_all = sig.sum()
            rank_pos = (sig * target_sub).sum()
            gap = gap + (rank_pos / rank_all)

        gap = gap / Q
        return 1.0 - gap

    def forward(self, image_features, text_features, logit_scale, logit_bias=None, output_dict=False):
        device = image_features.device
        logits_per_image, logits_per_text = self.get_logits(
            image_features, text_features, logit_scale, logit_bias=logit_bias
        )

        # determine positive indices (diagonal positives) depending on local/global mode
        if self.world_size > 1 and self.local_loss:
            # queries are local batch of size B; candidates are global size B*W
            B = image_features.shape[0]
            pos_idx = torch.arange(B, device=device, dtype=torch.long) + B * self.rank
        else:
            # queries cover the whole gathered set => positives are the diagonal
            Q = logits_per_image.shape[0]
            pos_idx = torch.arange(Q, device=device, dtype=torch.long)

        # Flatten-global SGAP (with optional negative-drop)
        loss = self._sgap_flatten_global_one_positive(logits_per_image, pos_idx)

        return {"contrastive_loss": loss} if output_dict else loss


class SGAPLossNoDrop(nn.Module):
    """
    SGAP computed on similarity logits.
    Assumes exactly ONE positive per query (CLIP diagonal).
    """

    def __init__(
        self,
        tau: float = 1e-3,
        local_loss: bool = False,
        gather_with_grad: bool = False,
        rank: int = 0,
        world_size: int = 1,
        use_horovod: bool = False,
    ):
        super().__init__()
        self.tau = tau
        self.local_loss = local_loss
        self.gather_with_grad = gather_with_grad
        self.rank = rank
        self.world_size = world_size
        self.use_horovod = use_horovod

    @staticmethod
    def _tau_sigmoid(x, tau: float):
        return torch.sigmoid((x / tau).clamp(-50, 50))

    def get_logits(self, image_features, text_features, logit_scale, logit_bias=None):
        # identical logic to ClipLoss.get_logits, but kept here for clarity
        if self.world_size > 1:
            all_image_features, all_text_features = gather_features(
                image_features,
                text_features,
                local_loss=self.local_loss,
                gather_with_grad=self.gather_with_grad,
                rank=self.rank,
                world_size=self.world_size,
                use_horovod=self.use_horovod,
            )

            if self.local_loss:
                logits_per_image = logit_scale * (image_features @ all_text_features.T)  # [B, B*W]
                logits_per_text  = logit_scale * (text_features  @ all_image_features.T) # [B, B*W]
            else:
                logits_per_image = logit_scale * (all_image_features @ all_text_features.T)  # [BW, BW]
                logits_per_text  = logits_per_image.T
        else:
            logits_per_image = logit_scale * (image_features @ text_features.T)
            logits_per_text  = logit_scale * (text_features  @ image_features.T)

        if logit_bias is not None:
            logits_per_image = logits_per_image + logit_bias
            logits_per_text  = logits_per_text  + logit_bias

        return logits_per_image, logits_per_text

    def _sgap_one_positive(self, logits: torch.Tensor, pos_idx: torch.Tensor) -> torch.Tensor:
        """
        logits: [Q, K] similarities for each query against candidates
        pos_idx: [Q] index of the single positive candidate for each query
        returns: scalar loss = 1 - mean( 1 / soft_rank(pos) )
        """
        Q, K = logits.shape
        pos_scores = logits.gather(1, pos_idx.view(-1, 1)).squeeze(1)  # [Q]

        # ensure the positive compares to itself as 1 (not 0.5 from sigmoid(0))
        sig = self._tau_sigmoid(logits - pos_scores[:, None], self.tau)  # [Q, K]

        # set positive column to 1 without in-place scatter
        pos_sig = sig.gather(1, pos_idx[:, None])                        # [Q,1]
        sig = sig + (1.0 - pos_sig) * F.one_hot(pos_idx, num_classes=K).to(sig.dtype)

        soft_rank = sig.sum(dim=1)            # [Q]
        gap = 1.0 / soft_rank                 # [Q]
        return 1.0 - gap.mean()

    def _sgap_flatten_global_one_positive(self, logits: torch.Tensor, pos_idx: torch.Tensor) -> torch.Tensor:
        """
        Flatten-global SGAP.
        logits: [Q, K]
        pos_idx: [Q] index of the positive column for each query row.
        Implements the original SGAP compute_gap over scores.flatten().
        """
        Q, K = logits.shape
        N = Q * K
        device = logits.device

        # Flatten scores
        scores = logits.reshape(-1)  # [N]

        # Positive positions in the flattened vector: p_q = q*K + pos_idx[q]
        rows = torch.arange(Q, device=device, dtype=torch.long)
        pos_flat = rows * K + pos_idx  # [Q]

        # Target vector over flattened scores: 1 at positives, 0 elsewhere
        target = torch.zeros(N, device=device, dtype=scores.dtype)
        target[pos_flat] = 1.0

        # Compute SGAP: average over positives
        gap = 0.0
        # Loop Q times (512 when batch=512) as requested
        for p in pos_flat:
            # sigmoid((s - s_p) / tau)
            sig = self._tau_sigmoid(scores - scores[p], self.tau)  # [N]

            # force self-compare to 1 (instead of 0.5)
            eye = torch.zeros_like(sig)
            eye[p] = 1.0
            sig = sig * (1 - eye) + eye

            #sig[p] = 1.0

            rank_all = sig.sum()
            rank_pos = (sig * target).sum()
            gap = gap + (rank_pos / rank_all)

        gap = gap / Q
        return 1.0 - gap

    def forward(self, image_features, text_features, logit_scale, logit_bias=None, output_dict=False):
        device = image_features.device
        logits_per_image, logits_per_text = self.get_logits(
            image_features, text_features, logit_scale, logit_bias=logit_bias
        )

        # determine positive indices (diagonal positives) depending on local/global mode
        if self.world_size > 1 and self.local_loss:
            # queries are local batch of size B; candidates are global size B*W
            B = image_features.shape[0]
            pos_idx = torch.arange(B, device=device, dtype=torch.long) + B * self.rank
        else:
            # queries cover the whole gathered set => positives are the diagonal
            Q = logits_per_image.shape[0]
            pos_idx = torch.arange(Q, device=device, dtype=torch.long)

        # TODO: this should not work with --local-loss argument
        loss = self._sgap_flatten_global_one_positive(logits_per_image, pos_idx)
        #loss_t = self._sgap_flatten_global_one_positive(logits_per_text,  pos_idx)
        #total = 0.5 * (loss_i + loss_t)

        return {"contrastive_loss": loss} if output_dict else loss


def list_mle(y_pred: torch.Tensor, y_true: torch.Tensor, eps: float = 1e-10) -> torch.Tensor:
    """
    ListMLE loss from "Listwise Approach to Learning to Rank - Theory and Algorithm".
    Adapted from https://github.com/Jam1ezhang/RankCLIP with device fix for randperm.

    y_pred: [batch_size, slate_length] predicted scores
    y_true: [batch_size, slate_length] ground-truth relevance scores
    Returns a scalar loss.
    """
    random_indices = torch.randperm(y_pred.shape[-1], device=y_pred.device)
    y_pred_shuffled = y_pred[:, random_indices]
    y_true_shuffled = y_true[:, random_indices]

    y_true_sorted, indices = y_true_shuffled.sort(descending=True, dim=-1)

    preds_sorted_by_true = torch.gather(y_pred_shuffled, dim=1, index=indices)

    max_pred_values, _ = preds_sorted_by_true.max(dim=1, keepdim=True)
    preds_sorted_by_true_minus_max = preds_sorted_by_true - max_pred_values

    cumsums = torch.cumsum(
        preds_sorted_by_true_minus_max.exp().flip(dims=[1]), dim=1
    ).flip(dims=[1])

    observation_loss = torch.log(cumsums + eps) - preds_sorted_by_true_minus_max

    return torch.mean(torch.sum(observation_loss, dim=1))


class RankCLIPLoss(nn.Module):
    """
    RankCLIP ranking losses: in-modal + cross-modal ListMLE terms.

    Faithfully reproduces the loss from https://github.com/Jam1ezhang/RankCLIP:
      - in-modal  rank loss  (lambda1 > 0): ranks images by image-sim using text-sim as target, and vice-versa
      - cross-modal rank loss (lambda2 > 0): ranks i2t logits using t2i logits as target, and vice-versa

    rank_weight schedule (identical to original):
      rank_weight = clip(3*(epoch-1)/(total_epochs-1), 0, 2)
    Normalization per term: / _NORM (32, same as original) / global_batch_size

    Does NOT include InfoNCE — add --aux-clip-loss to combine with it.
    Call set_epoch(epoch) at the start of every epoch (done automatically by main.py).
    """

    _NORM: int = 32  # fixed constant from the original RankCLIP repo

    def __init__(
        self,
        lambda1: float = 1.0,           # > 0: enable in-modal rank loss
        lambda2: float = 1.0,           # > 0: enable cross-modal rank loss
        total_epochs: int = 32,
        fixed_weight: Optional[float] = None,  # if set, bypasses the epoch schedule
        gather_with_grad: bool = False,
        rank: int = 0,
        world_size: int = 1,
        use_horovod: bool = False,
    ):
        super().__init__()
        self.lambda1 = float(lambda1)
        self.lambda2 = float(lambda2)
        self.total_epochs = int(total_epochs)
        self.fixed_weight = None if fixed_weight is None else float(fixed_weight)
        self.gather_with_grad = gather_with_grad
        self.rank = rank
        self.world_size = world_size
        self.use_horovod = use_horovod
        # initialise: if fixed_weight is given use it immediately, else 0 until set_epoch is called
        self._rank_weight: float = self.fixed_weight if self.fixed_weight is not None else 0.0

    def set_epoch(self, epoch: int) -> None:
        if self.fixed_weight is not None:
            self._rank_weight = self.fixed_weight
            return
        current_epoch = min(int(epoch), self.total_epochs)
        w = (3.0 * (current_epoch - 1)) / max(1, self.total_epochs - 1)
        self._rank_weight = min(2.0, max(0.0, w))

    @property
    def rank_weight(self) -> float:
        return self._rank_weight

    def forward(
        self,
        image_features,
        text_features,
        logit_scale,
        logit_bias=None,
        output_dict=False,
    ):
        device = image_features.device

        if self.world_size > 1:
            all_image_features, all_text_features = gather_features(
                image_features,
                text_features,
                local_loss=False,
                gather_with_grad=self.gather_with_grad,
                rank=self.rank,
                world_size=self.world_size,
                use_horovod=self.use_horovod,
            )
        else:
            all_image_features = image_features
            all_text_features = text_features

        N = all_image_features.shape[0]
        scale = logit_scale  # already exp(log_scale) from model output

        logits_i2t = scale * (all_image_features @ all_text_features.T)  # [N, N]
        if logit_bias is not None:
            logits_i2t = logits_i2t + logit_bias
        logits_t2i = logits_i2t.T                                         # [N, N]

        zero = torch.zeros([], device=device, dtype=image_features.dtype)

        inmodal_loss = zero
        if self.lambda1 > 0:
            logits_i2i = scale * (all_image_features @ all_image_features.T)  # [N, N]
            logits_t2t = scale * (all_text_features  @ all_text_features.T)   # [N, N]
            inmodal_loss = (
                list_mle(logits_i2i, logits_t2t) + list_mle(logits_t2t, logits_i2i)
            ) / self._NORM

        crossmodal_loss = zero
        if self.lambda2 > 0:
            crossmodal_loss = (
                list_mle(logits_i2t, logits_t2i) + list_mle(logits_t2i, logits_i2t)
            ) / self._NORM

        rw = self._rank_weight
        inmodal_scaled    = rw * inmodal_loss    / N
        crossmodal_scaled = rw * crossmodal_loss / N

        if output_dict:
            return {
                "rankclip_inmodal":    inmodal_scaled,
                "rankclip_crossmodal": crossmodal_scaled,
            }
        return inmodal_scaled + crossmodal_scaled


class AuxClipLoss(nn.Module):
    """
    Wraps any primary contrastive loss and adds a weighted InfoNCE (ClipLoss) term.

    Enabled via --aux-clip-loss flag.  Works with RankCLIPLoss, SGAPLoss, SigLipLoss,
    or any other loss that shares the same forward signature.
    set_epoch() is forwarded to the primary loss if it supports it.
    """

    def __init__(
        self,
        primary_loss: nn.Module,
        clip_loss: "ClipLoss",
        clip_weight: float = 1.0,
    ):
        super().__init__()
        self.primary_loss = primary_loss
        self.clip_loss = clip_loss
        self.clip_weight = float(clip_weight)

    def set_epoch(self, epoch: int) -> None:
        if hasattr(self.primary_loss, "set_epoch"):
            self.primary_loss.set_epoch(epoch)

    def forward(
        self,
        image_features,
        text_features,
        logit_scale,
        logit_bias=None,
        output_dict=False,
    ):
        primary_out = self.primary_loss(
            image_features, text_features, logit_scale,
            logit_bias=logit_bias, output_dict=True,
        )
        clip_out = self.clip_loss(
            image_features, text_features, logit_scale,
            logit_bias=logit_bias, output_dict=True,
        )

        combined = dict(primary_out)
        combined["aux_clip_loss"] = self.clip_weight * clip_out["contrastive_loss"]

        if output_dict:
            return combined
        return sum(combined.values())


class SmoothAPLoss(nn.Module):
    """
    SmoothAP (SAP) contrastive loss for CLIP, adapted for cross-modal retrieval.

    Faithfully reproduces the AP computation from the original SAP formulation:
      tau_sigmoid(x) = sigmoid(x / tau)
      AP_i = sum_k [ (1 + sum_j tau_sig(s_ij - s_ik)) /
                     (1 + sum_j tau_sig(s_ij - s_ik)) * pos_k ] / n_pos

    Cross-modal adaptation:
      - logits = logit_scale * image_features @ text_features.T  [B, B]
      - target  = identity matrix (image_i ↔ text_i is the only positive)
      - No diagonal mask needed (images and texts are distinct modalities)
      - loss = (1 - mean_AP_i2t + 1 - mean_AP_t2i) / 2

    Does NOT include InfoNCE — add --aux-clip-loss to combine with it.
    """

    def __init__(
        self,
        tau: float = 0.01,
        gather_with_grad: bool = False,
        rank: int = 0,
        world_size: int = 1,
        use_horovod: bool = False,
    ):
        super().__init__()
        self.tau = tau
        self.gather_with_grad = gather_with_grad
        self.rank = rank
        self.world_size = world_size
        self.use_horovod = use_horovod

    def _tau_sigmoid(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid((x / self.tau).clamp(-50, 50))

    def _compute_ap(self, scores: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        # scores: [B, B]  labels: [B, B] binary (identity matrix for CLIP)
        device = scores.device
        ap_scores = []
        for idx in range(scores.shape[0]):
            pos_mask = labels[idx].bool()
            if pos_mask.sum() == 0:
                continue
            # diff[k, j] = scores[idx, j] - scores[idx, pos_k]  shape [n_pos, B]
            diff = scores[idx].view(1, -1) - scores[idx][pos_mask].view(-1, 1)
            soft = self._tau_sigmoid(diff)                        # [n_pos, B]
            rk     = 1.0 + soft.sum(-1)                           # [n_pos]
            pos_rk = 1.0 + (soft * pos_mask.float()).sum(-1)      # [n_pos]
            ap = (pos_rk / rk).sum() / pos_mask.float().sum()
            ap_scores.append(ap)
        if not ap_scores:
            return torch.zeros(1, device=device, requires_grad=True)
        return torch.stack(ap_scores)

    def forward(
        self,
        image_features,
        text_features,
        logit_scale,
        logit_bias=None,
        output_dict=False,
    ):
        if self.world_size > 1:
            all_image_features, all_text_features = gather_features(
                image_features,
                text_features,
                local_loss=False,
                gather_with_grad=self.gather_with_grad,
                rank=self.rank,
                world_size=self.world_size,
                use_horovod=self.use_horovod,
            )
        else:
            all_image_features = image_features
            all_text_features  = text_features

        B      = all_image_features.shape[0]
        device = all_image_features.device

        logits = logit_scale * (all_image_features @ all_text_features.T)  # [B, B]
        labels = torch.eye(B, device=device)                               # diagonal positives

        ap_i2t = self._compute_ap(logits,   labels)
        ap_t2i = self._compute_ap(logits.T, labels)    # labels.T == labels (identity)

        loss = (2.0 - ap_i2t.mean() - ap_t2i.mean()) / 2.0

        if output_dict:
            return {"smoothap_loss": loss}
        return loss


class ClipSGAPScheduledLoss(nn.Module):
    """
    Combines:
      ClipLoss (InfoNCE) + SGAPLoss
    with epoch-based schedules for lambda, tau, and drop.

    Usage:
      criterion = ClipSGAPScheduledLoss(...)
      for epoch in range(32):
          criterion.set_epoch(epoch)
          loss = criterion(image_features, text_features, logit_scale, logit_bias)
    """

    def __init__(
        self,
        clip_loss: ClipLoss,
        sgap_loss: SGAPLoss,
        total_epochs: int = 32,

        # lambda schedule
        warmup_epochs: int = 4,
        ramp_end_epoch: int = 12,
        lam_max: float = 1.0,
        schedule: str = "cosine",  # "linear" or "cosine"

        # SGAP schedules
        tau_start: float = 0.2,
        tau_end: float = 1e-3,
        drop_start: float = 0.0,
        drop_end: float = 0.95,

        # SGAP symmetry
        symmetric_sgap: bool = False,
    ):
        super().__init__()
        self.clip_loss = clip_loss
        self.sgap_loss = sgap_loss

        self.total_epochs = int(total_epochs)
        self.warmup_epochs = int(warmup_epochs)
        self.ramp_end_epoch = int(ramp_end_epoch)
        self.lam_max = float(lam_max)
        assert schedule in ("linear", "cosine")
        self.schedule = schedule

        self.tau_start = float(tau_start)
        self.tau_end = float(tau_end)
        self.drop_start = float(drop_start)
        self.drop_end = float(drop_end)

        self.symmetric_sgap = bool(symmetric_sgap)

        self._epoch = 0
        self._lam = 0.0

    def set_epoch(self, epoch: int):
        self._epoch = int(epoch)
        ramp_fn = _cosine if self.schedule == "cosine" else _linear

        # lambda: 0 during warmup, then ramp to lam_max by ramp_end_epoch
        self._lam = ramp_fn(self._epoch, self.warmup_epochs, self.ramp_end_epoch, 0.0, self.lam_max)

        # tau: anneal over full training AFTER warmup (more stable)
        self.sgap_loss.tau = ramp_fn(self._epoch, self.warmup_epochs, self.total_epochs - 1, self.tau_start, self.tau_end)

        # drop: increase only while SGAP is coming in
        self.sgap_loss.drop = ramp_fn(self._epoch, self.warmup_epochs, self.ramp_end_epoch, self.drop_start, self.drop_end)

    @property
    def lam(self) -> float:
        return float(self._lam)

    def forward(self, image_features, text_features, logit_scale, logit_bias=None, output_dict=False):
        # CLIP InfoNCE
        clip_out = self.clip_loss(
            image_features, text_features, logit_scale, logit_bias=logit_bias, output_dict=True
        )
        clip = clip_out["contrastive_loss"]

        # SGAP (optionally symmetric)
        if self.symmetric_sgap:
            # compute logits once (same semantics as in your losses)
            logits_per_image, logits_per_text = self.sgap_loss.get_logits(
                image_features, text_features, logit_scale, logit_bias=logit_bias
            )

            device = image_features.device
            if self.sgap_loss.world_size > 1 and self.sgap_loss.local_loss:
                B = image_features.shape[0]
                pos_idx = torch.arange(B, device=device, dtype=torch.long) + B * self.sgap_loss.rank
            else:
                Q = logits_per_image.shape[0]
                pos_idx = torch.arange(Q, device=device, dtype=torch.long)

            sgap_i = self.sgap_loss._sgap_flatten_global_one_positive(logits_per_image, pos_idx)
            sgap_t = self.sgap_loss._sgap_flatten_global_one_positive(logits_per_text.T, pos_idx)

            sgap = 0.5 * (sgap_i + sgap_t)
        else:
            sgap = self.sgap_loss(
                image_features, text_features, logit_scale, logit_bias=logit_bias, output_dict=False
            )

        lam = self.lam
        loss = (1.0 - lam) * clip + lam * sgap

        if output_dict:
            return {
                "contrastive_loss": loss,
                "clip_loss": clip.detach(),
                "sgap_loss": sgap.detach(),
                "lam": torch.tensor(lam, device=loss.device),
                "tau": torch.tensor(float(self.sgap_loss.tau), device=loss.device),
                "drop": torch.tensor(float(getattr(self.sgap_loss, "drop", 0.0)), device=loss.device),
            }
        return loss


class CoCaLoss(ClipLoss):
    def __init__(
            self,
            caption_loss_weight,
            clip_loss_weight,
            pad_id=0,  # pad_token for open_clip custom tokenizer
            local_loss=False,
            gather_with_grad=False,
            cache_labels=False,
            rank=0,
            world_size=1,
            use_horovod=False,
    ):
        super().__init__(
            local_loss=local_loss,
            gather_with_grad=gather_with_grad,
            cache_labels=cache_labels,
            rank=rank,
            world_size=world_size,
            use_horovod=use_horovod
        )

        self.clip_loss_weight = clip_loss_weight
        self.caption_loss_weight = caption_loss_weight
        self.caption_loss = nn.CrossEntropyLoss(ignore_index=pad_id)

    def forward(self, image_features, text_features, logits, labels, logit_scale, output_dict=False):
        if self.clip_loss_weight:
            clip_loss = super().forward(image_features, text_features, logit_scale)
            clip_loss = self.clip_loss_weight * clip_loss
        else:
            clip_loss = torch.tensor(0, device=logits.device)

        caption_loss = self.caption_loss(
            logits.permute(0, 2, 1),
            labels,
        )
        caption_loss = caption_loss * self.caption_loss_weight

        if output_dict:
            return {"contrastive_loss": clip_loss, "caption_loss": caption_loss}

        return clip_loss, caption_loss


class DistillClipLoss(ClipLoss):

    def dist_loss(self, teacher_logits, student_logits):
        return -(teacher_logits.softmax(dim=1) * student_logits.log_softmax(dim=1)).sum(dim=1).mean(dim=0)

    def forward(
            self,
            image_features,
            text_features,
            logit_scale,
            dist_image_features,
            dist_text_features,
            dist_logit_scale,
            output_dict=False,
    ):
        logits_per_image, logits_per_text = \
            self.get_logits(image_features, text_features, logit_scale)

        dist_logits_per_image, dist_logits_per_text = \
            self.get_logits(dist_image_features, dist_text_features, dist_logit_scale)

        labels = self.get_ground_truth(image_features.device, logits_per_image.shape[0])

        contrastive_loss = (
            F.cross_entropy(logits_per_image, labels) +
            F.cross_entropy(logits_per_text, labels)
        ) / 2

        distill_loss = (
            self.dist_loss(dist_logits_per_image, logits_per_image) +
            self.dist_loss(dist_logits_per_text, logits_per_text)
        ) / 2

        if output_dict:
            return {"contrastive_loss": contrastive_loss, "distill_loss": distill_loss}

        return contrastive_loss, distill_loss


def neighbour_exchange(from_rank, to_rank, tensor, group=None):
    tensor_recv = torch.zeros_like(tensor)
    send_op = torch.distributed.P2POp(
        torch.distributed.isend,
        tensor,
        to_rank,
        group=group,
    )
    recv_op = torch.distributed.P2POp(
        torch.distributed.irecv,
        tensor_recv,
        from_rank,
        group=group,
    )
    reqs = torch.distributed.batch_isend_irecv([send_op, recv_op])
    for req in reqs:
        req.wait()
    return tensor_recv


def neighbour_exchange_bidir(left_rank, right_rank, tensor_to_left, tensor_to_right, group=None):
    tensor_from_left = torch.zeros_like(tensor_to_right)
    tensor_from_right = torch.zeros_like(tensor_to_left)
    send_op_left = torch.distributed.P2POp(
        torch.distributed.isend,
        tensor_to_left,
        left_rank,
        group=group,
    )
    send_op_right = torch.distributed.P2POp(
        torch.distributed.isend,
        tensor_to_right,
        right_rank,
        group=group,
    )
    recv_op_left = torch.distributed.P2POp(
        torch.distributed.irecv,
        tensor_from_left,
        left_rank,
        group=group,
    )
    recv_op_right = torch.distributed.P2POp(
        torch.distributed.irecv,
        tensor_from_right,
        right_rank,
        group=group,
    )
    reqs = torch.distributed.batch_isend_irecv([send_op_right, send_op_left, recv_op_right, recv_op_left])
    for req in reqs:
        req.wait()
    return tensor_from_right, tensor_from_left


class NeighbourExchange(torch.autograd.Function):
    @staticmethod
    def forward(ctx, from_rank, to_rank, group, tensor):
        ctx.group = group
        ctx.from_rank = from_rank
        ctx.to_rank = to_rank
        return neighbour_exchange(from_rank, to_rank, tensor, group=group)

    @staticmethod
    def backward(ctx, grad_output):
        return (None, None, None) + (NeighbourExchange.apply(ctx.to_rank, ctx.from_rank, ctx.group, grad_output),)


def neighbour_exchange_with_grad(from_rank, to_rank, tensor, group=None):
    return NeighbourExchange.apply(from_rank, to_rank, group, tensor)


class NeighbourExchangeBidir(torch.autograd.Function):
    @staticmethod
    def forward(ctx, left_rank, right_rank, group, tensor_to_left, tensor_to_right):
        ctx.group = group
        ctx.left_rank = left_rank
        ctx.right_rank = right_rank
        return neighbour_exchange_bidir(left_rank, right_rank, tensor_to_left, tensor_to_right, group=group)

    @staticmethod
    def backward(ctx, *grad_outputs):
        return (None, None, None) + \
            NeighbourExchangeBidir.apply(ctx.right_rank, ctx.left_rank, ctx.group, *grad_outputs)


def neighbour_exchange_bidir_with_grad(left_rank, right_rank, tensor_to_left, tensor_to_right, group=None):
    return NeighbourExchangeBidir.apply(left_rank, right_rank, group, tensor_to_left, tensor_to_right)


class SigLipLoss(nn.Module):
    """ Sigmoid Loss for Language Image Pre-Training (SigLIP)
    https://arxiv.org/abs/2303.15343

    This implements the pairwise sigmoid loss on the image-text similarity matrix.
    We treat diagonal pairs as positives (+1) and all others as negatives (-1).

    In distributed training, we add extra NEGATIVE-ONLY terms by pairing local images with
    text features from other ranks (so we get more negatives), and finally average over world_size
    to keep loss scale roughly invariant.
    """

    def __init__(
        self,
        cache_labels: bool = False,
        rank: int = 0,
        world_size: int = 1,
        dist_impl: Optional[str] = None,
    ):
        super().__init__()
        self.cache_labels = cache_labels
        self.rank = rank
        self.world_size = world_size
        self.dist_impl = dist_impl or "bidir"
        assert self.dist_impl in ("bidir", "shift", "reduce", "gather")

        # (optional) cache not currently used — left for compatibility
        self.prev_num_logits = 0
        self.labels = {}

    @staticmethod
    def get_ground_truth(device, dtype, num_logits: int, negative_only: bool = False) -> torch.Tensor:
        """
        Returns labels matrix Y in {-1, +1} of shape [B, B].
        If negative_only=True, returns all -1 (no positives).
        """
        labels = -torch.ones((num_logits, num_logits), device=device, dtype=dtype)
        if not negative_only:
            labels = labels + 2.0 * torch.eye(num_logits, device=device, dtype=dtype)  # diag becomes +1
        return labels

    @staticmethod
    def get_logits(image_features, text_features, logit_scale, logit_bias=None):
        logits = logit_scale * (image_features @ text_features.T)
        if logit_bias is not None:
            logits = logits + logit_bias
        return logits

    def _loss(
        self,
        image_features,
        text_features,
        logit_scale,
        logit_bias=None,
        negative_only: bool = False,
    ):
        """
        Pairwise sigmoid loss on the [B, B] (or [B, B_other]) matrix.
        For negative_only=True, labels are all -1.
        Normalized by local batch size (B).
        """
        logits = self.get_logits(image_features, text_features, logit_scale, logit_bias)
        B = image_features.shape[0]

        labels = self.get_ground_truth(
            device=image_features.device,
            dtype=logits.dtype,   # labels match logits dtype
            num_logits=B,
            negative_only=negative_only,
        )

        # SigLIP: sum_{i,j} log(1 + exp(-y_ij * s_ij))  ==  -logsigmoid(y*s)
        loss = -F.logsigmoid(labels * logits).sum() / B
        return loss

    def forward(self, image_features, text_features, logit_scale, logit_bias=None, output_dict=False):
        # local term includes positives on diag + negatives within local batch
        loss = self._loss(image_features, text_features, logit_scale, logit_bias, negative_only=False)

        if self.world_size > 1:
            if self.dist_impl == "bidir":
                right_rank = (self.rank + 1) % self.world_size
                left_rank = (self.rank - 1 + self.world_size) % self.world_size
                text_to_right = text_to_left = text_features

                num_bidir, remainder = divmod(self.world_size - 1, 2)
                for _ in range(num_bidir):
                    recv_right, recv_left = neighbour_exchange_bidir_with_grad(
                        left_rank, right_rank, text_to_left, text_to_right
                    )
                    loss = loss + self._loss(image_features, recv_left,  logit_scale, logit_bias, negative_only=True)
                    loss = loss + self._loss(image_features, recv_right, logit_scale, logit_bias, negative_only=True)
                    text_to_left, text_to_right = recv_left, recv_right

                if remainder:
                    recv = neighbour_exchange_with_grad(left_rank, right_rank, text_to_right)
                    loss = loss + self._loss(image_features, recv, logit_scale, logit_bias, negative_only=True)

            elif self.dist_impl == "shift":
                right_rank = (self.rank + 1) % self.world_size
                left_rank = (self.rank - 1 + self.world_size) % self.world_size
                text_to_right = text_features
                for _ in range(self.world_size - 1):
                    text_from_left = neighbour_exchange_with_grad(left_rank, right_rank, text_to_right)
                    loss = loss + self._loss(image_features, text_from_left, logit_scale, logit_bias, negative_only=True)
                    text_to_right = text_from_left

            elif self.dist_impl == "reduce":
                # NOTE: all_reduce trick is usually less efficient, but kept for compatibility
                for i in range(self.world_size):
                    text_from_other = torch.distributed.nn.all_reduce(
                        text_features * (self.rank == i),
                        torch.distributed.ReduceOp.SUM,
                    )
                    if i != self.rank:
                        loss = loss + self._loss(image_features, text_from_other, logit_scale, logit_bias, negative_only=True)

            elif self.dist_impl == "gather":
                all_text = torch.distributed.nn.all_gather(text_features)
                for i in range(self.world_size):
                    if i != self.rank:
                        loss = loss + self._loss(image_features, all_text[i], logit_scale, logit_bias, negative_only=True)

            # keep loss magnitude roughly invariant wrt world_size
            loss = loss / float(self.world_size)

        return {"contrastive_loss": loss} if output_dict else loss
