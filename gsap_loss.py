"""Minimal reference implementation of gSAP and of the ranking-loss family it belongs to.

Single file, no dependencies besides PyTorch. It is meant to be read and copied; the training code in
`src/open_clip/loss.py` (class `SGAPLoss`) computes the same values with chunking, checkpointing and an
exact split of the positives across GPUs, and `tests/check_reference.py` compares the two.

Every loss here takes the similarity matrix of a batch, with matching pairs on the diagonal, and ranks
each positive against a list of scores with a sigmoid of temperature tau:

    R-_p = sum over negatives n of sigmoid((s_n - s_p) / tau)        soft number of negatives above p
    R+_p = 1 + sum over other positives q of sigmoid((s_q - s_p) / tau)
    P_p  = R+_p / (R+_p + R-_p)                                       soft precision at p

    scope      "global": the list is the whole matrix          "query": the row of p, and its column
    positives  "include": P_p as above (AP)                    "exclude": P_p = 1 / (1 + R-_p) (PNP)
    agg        "ap":     1 - mean P                            "log":  -mean log P
               "boxcox": (1 - mean P^gamma) / gamma            "pow":  1 - mean P^gamma

    gSAP                 = global, include, ap          mSAP (Smooth-AP)  = query, ap
    PNP-Ds / PNP-Dq      = query, log / pow(alpha)      global PNP-Ds/Dq  = global, exclude, log / pow(alpha)
    gSAP with -log       = global, include, log         annealed gSAP     = global, include, boxcox, gamma 0 -> 1
"""
import torch


def _aggregate(prec, agg, gamma):
    if agg == "ap":
        return 1.0 - prec.mean()
    if agg == "log" or (agg == "boxcox" and gamma < 1e-2):
        return -prec.clamp_min(1e-12).log().mean()
    if agg == "boxcox":
        return (1.0 - prec.clamp_min(1e-12).pow(gamma).mean()) / gamma
    if agg == "pow":
        return 1.0 - prec.clamp_min(1e-12).pow(gamma).mean()
    raise ValueError(agg)


def _precision_global(scores, tau, positives, chunk):
    n = scores.shape[0]
    flat = scores.reshape(-1)
    idx = torch.arange(n, device=scores.device) * (n + 1)          # the diagonal in the flattened matrix
    s_pos = flat[idx]
    prec = []
    for a in range(0, n, chunk):                                    # chunk positives: each needs n^2 comparisons
        sig = torch.sigmoid((flat[None, :] - s_pos[a:a + chunk, None]) / tau)
        rank_all = sig.sum(1) + 0.5                                 # 1 + all others (the self term sigmoid(0) = 0.5 becomes 1)
        rank_pos = sig[:, idx].sum(1) + 0.5                         # 1 + the other positives
        if positives == "include":
            prec.append(rank_pos / rank_all)
        else:
            prec.append(1.0 / (1.0 + rank_all - rank_pos))
    return torch.cat(prec)


def _precision_per_query(scores, tau):
    sig = torch.sigmoid((scores - scores.diagonal()[:, None]) / tau)
    return 1.0 / (sig.sum(1) + 0.5)                                 # one positive per query: P = 1 / soft rank


def ranking_loss(scores, tau=0.01, scope="global", positives="include", agg="ap", gamma=1.0, chunk=64):
    """scores: [N, N] cosine similarities (not multiplied by a logit scale), matching pairs on the diagonal."""
    if scope == "query":
        return 0.5 * (_aggregate(_precision_per_query(scores, tau), agg, gamma)
                      + _aggregate(_precision_per_query(scores.t(), tau), agg, gamma))
    return _aggregate(_precision_global(scores, tau, positives, chunk), agg, gamma)


def gsap_loss(image_features, text_features, tau=0.01, gamma=1.0):
    """gSAP on L2-normalized features. gamma = 1 is the paper's loss, 1 - AP over all pairs of the batch;
    gamma = 0 is its -log version; values in between follow the Box-Cox family used to anneal from one to the other."""
    scores = image_features.float() @ text_features.float().t()
    return ranking_loss(scores, tau=tau, scope="global", positives="include", agg="boxcox", gamma=gamma)


def anneal_gamma(step, total_steps, start=0.25, end=0.5):
    """The schedule of our from-scratch runs: gamma = 0 for the first quarter of training, linear to 1 over the second."""
    t = step / max(1, total_steps)
    return min(1.0, max(0.0, (t - start) / (end - start)))
