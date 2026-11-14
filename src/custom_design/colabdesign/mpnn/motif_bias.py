"""Context-aware decoding bias for ProteinMPNN — sequence-liability motifs.

Not vendored code. This is the kernel the patched decode loop in ``sample.py``
calls, and it lives beside that file because the two share an array layout.

A static ``[L x 20]`` bias matrix (see ``src/design/mpnn_bias.py``) cannot
express a motif. A motif is sequence-context-dependent: deamidation ``NG/NS/NT``,
isomerisation ``DG/DP``, N-glycosylation sequons ``N-X-S/T`` with ``X != P``.
Whether ``G`` at position ``i+1`` is a liability depends on what was placed at
``i``, and at the time the bias matrix is built neither is decided.

ProteinMPNN decodes autoregressively in a random order, and the partially
decoded sequence is carried through the scan as ``x["S"]`` — a ``[L, 21]``
one-hot that is all zeros at positions not yet visited. That carry is enough to
make the bias context-aware.

**The decoding order is not pinned.** ProteinMPNN is trained order-agnostically
and a random order is a source of sample diversity, so constraining it would
cost diversity for no coverage gain. Instead, a motif needs *all* of its members,
so the member decoded **last** is penalised, conditional on the others already
being present. If ``N`` lands before ``G``, ``G`` is penalised at ``i+1``; if
``G`` lands first, ``N`` is penalised at ``i``. Exactly one member of any
completed motif is penalised, whatever the order.

**Chains.** ``S`` holds every chain of the complex concatenated, so an offset
from an anchor near the end of one chain lands inside the next one. A liability
motif is a property of a single polypeptide, and a pattern read across the
target/binder junction is not one, so :func:`motif_logit_bias` takes the
``chain_idx`` the sampler already carries and treats a member outside the
anchor's chain as absent.

Members
-------
A motif is a tuple of members at fixed offsets from an anchor. Each member has:

``residues``
    which amino acids satisfy it, e.g. ``"N"``, ``"GST"``, or ``"!P"`` for
    "anything but proline".
``penalise``
    whether this member may be the one that gets penalised. A member that only
    guards the motif (the ``X`` of a sequon) is not penalised, because
    penalising 19 of 20 amino acids at a position is equivalent to forcing the
    twentieth.
``optimistic``
    whether an undecoded position counts as satisfying the member. This is what
    keeps coverage exact for a guard member: the sequon fires on ``N`` and
    ``S/T`` alone, and is cancelled only if ``X`` has already been decoded as
    proline.

Alphabet
--------
Every array here is indexed in **ProteinMPNN's** alphabet
(``ACDEFGHIKLMNPQRSTVWYX``), not ColabDesign's, because the kernel runs inside
the sampler after ColabDesign has converted its inputs. ``_aa_convert`` in
``colabdesign/mpnn/model.py`` converts ``S`` and ``bias`` only, so these arrays
are built in the sampler's alphabet from the start.
"""

from dataclasses import dataclass, field
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

try:  # pragma: no cover - jax is present wherever the sampler runs
    import jax.numpy as jnp
except ImportError:  # pragma: no cover
    jnp = np

#: ProteinMPNN's residue order. ``X`` is the 21st (unknown) column.
MPNN_ALPHABET = "ACDEFGHIKLMNPQRSTVWYX"

#: ColabDesign / AlphaFold residue order, for callers that need to translate.
AF_ALPHABET = "ARNDCQEGHILKMFPSTWYVX"

#: The 20 standard amino acids, used to expand a negated ``residues`` spec.
STANDARD_AA = "ACDEFGHIKLMNPQRSTVWY"


def residue_indicator(residues: str, alphabet: str = MPNN_ALPHABET) -> np.ndarray:
    """``[len(alphabet)]`` indicator over ``residues``.

    ``"!P"`` means the 20 standard amino acids except proline. The unknown
    column ``X`` is never selected.
    """
    if residues.startswith("!"):
        wanted = set(STANDARD_AA) - set(residues[1:])
    else:
        wanted = set(residues)
    unknown = wanted - set(STANDARD_AA)
    if unknown:
        raise ValueError(f"not amino acids: {sorted(unknown)}")
    return np.array([1.0 if a in wanted else 0.0 for a in alphabet], dtype=np.float32)


@dataclass(frozen=True)
class MotifMember:
    """One position of a motif, at ``offset`` residues from the anchor."""

    offset: int
    residues: str
    penalise: bool = True
    optimistic: bool = False


@dataclass(frozen=True)
class Motif:
    """A liability pattern and the strength of the penalty applied to it."""

    name: str
    members: Tuple[MotifMember, ...]
    weight: float = 0.0
    note: str = ""

    def with_weight(self, weight: float) -> "Motif":
        return Motif(self.name, self.members, float(weight), self.note)


#: The liability motifs BindCraft has no filter for. Adding one is data: a new
#: entry here, no new code.
LIABILITY_MOTIFS: Dict[str, Motif] = {
    "deamidation": Motif(
        "deamidation",
        (MotifMember(0, "N"), MotifMember(1, "GST")),
        note="NG/NS/NT — asparagine deamidation, the classic storage liability",
    ),
    "isomerisation": Motif(
        "isomerisation",
        (MotifMember(0, "D"), MotifMember(1, "GP")),
        note="DG/DP — aspartate isomerisation",
    ),
    "glycosylation": Motif(
        "glycosylation",
        (
            MotifMember(0, "N"),
            MotifMember(1, "!P", penalise=False, optimistic=True),
            MotifMember(2, "ST"),
        ),
        note="N-X-S/T with X != P — N-linked glycosylation sequon",
    ),
}


def motif_names() -> Tuple[str, ...]:
    return tuple(LIABILITY_MOTIFS)


def resolve_motifs(weights: Dict[str, float]) -> Tuple[Motif, ...]:
    """Select the built-in motifs named in ``weights`` with a non-zero weight."""
    out = []
    for name, weight in weights.items():
        if name not in LIABILITY_MOTIFS:
            raise KeyError(f"unknown motif {name!r}; known: {sorted(LIABILITY_MOTIFS)}")
        if weight:
            out.append(LIABILITY_MOTIFS[name].with_weight(weight))
    return tuple(out)


def build_motif_arrays(
    motifs: Sequence[Motif], alphabet: str = MPNN_ALPHABET
) -> Optional[Dict[str, np.ndarray]]:
    """Pack a motif set into the fixed-shape arrays :func:`motif_logit_bias` reads.

    ``M`` motifs, padded to the widest ``K`` members:

    ``offset``      ``[M, K]`` int32, offset of each member from the anchor
    ``allowed``     ``[M, K, A]`` float32 indicator of satisfying residues
    ``penalise``    ``[M, K]`` float32 in {0, 1}
    ``optimistic``  ``[M, K]`` float32 in {0, 1}
    ``active``      ``[M, K]`` float32 in {0, 1}, 0 for padding
    ``weight``      ``[M]`` float32

    Every value is an array, so the dict passes through ``jax.jit`` as a pytree.

    Returns ``None`` when no motif carries a non-zero weight, so the caller can
    leave the sampler on its stock code path.
    """
    motifs = [m for m in motifs if m.weight]
    if not motifs:
        return None

    M = len(motifs)
    K = max(len(m.members) for m in motifs)
    A = len(alphabet)

    offset = np.zeros((M, K), np.int32)
    allowed = np.zeros((M, K, A), np.float32)
    penalise = np.zeros((M, K), np.float32)
    optimistic = np.zeros((M, K), np.float32)
    active = np.zeros((M, K), np.float32)
    weight = np.zeros((M,), np.float32)

    for m, motif in enumerate(motifs):
        if len(motif.members) < 2:
            raise ValueError(f"motif {motif.name!r} needs at least two members")
        if not any(x.penalise for x in motif.members):
            raise ValueError(f"motif {motif.name!r} has no penalisable member")
        weight[m] = motif.weight
        for k, member in enumerate(motif.members):
            offset[m, k] = member.offset
            allowed[m, k] = residue_indicator(member.residues, alphabet)
            penalise[m, k] = float(member.penalise)
            optimistic[m, k] = float(member.optimistic)
            active[m, k] = 1.0

    return {
        "offset": offset,
        "allowed": allowed,
        "penalise": penalise,
        "optimistic": optimistic,
        "active": active,
        "weight": weight,
    }


def motif_logit_bias(S, t, motif: Dict[str, np.ndarray], chain_idx):
    """Additive logit bias for the positions decoded at this step. ``[C, A]``.

    Args:
        S: ``[L, A]`` partially decoded one-hot carry. Rows for positions not
            yet decoded are all zero, which is what makes "already present"
            testable without the decoding order.
        t: ``[C]`` positions being decoded at this step (``C > 1`` only for
            tied/homooligomer decoding).
        motif: arrays from :func:`build_motif_arrays`.
        chain_idx: ``[L]`` chain number per position, as the sampler carries it.
            A member landing in a different chain from its anchor counts as
            absent, so no motif spans a chain boundary.

    The value at ``(c, a)`` is minus the summed weight of every motif that
    placing residue ``a`` at position ``t[c]`` would complete.
    """
    offset = jnp.asarray(motif["offset"])
    allowed = jnp.asarray(motif["allowed"])
    penalise = jnp.asarray(motif["penalise"])
    optimistic = jnp.asarray(motif["optimistic"])
    active = jnp.asarray(motif["active"])
    weight = jnp.asarray(motif["weight"])

    L = S.shape[0]
    M, K = offset.shape
    t = jnp.atleast_1d(jnp.asarray(t))
    chain_idx = jnp.asarray(chain_idx)

    # Does the residue already at each position satisfy each member?
    match = jnp.einsum("la,mka->mkl", S, allowed)
    decoded = S.sum(-1)                                        # [L], 0 or 1
    match = jnp.where(decoded[None, None, :] > 0, match, optimistic[..., None])
    # padded members must not veto anything
    match = jnp.where(active[..., None] > 0, match, 1.0)

    # For member j decoded at position t, member l sits at t + (o_l - o_j).
    delta = offset[:, None, :] - offset[:, :, None]            # [M, K(j), K(l)]
    idx = delta[..., None] + t[None, None, None, :]            # [M, K, K, C]
    safe_idx = jnp.clip(idx, 0, L - 1)
    # a member outside the range of the sequence, or in a different chain from
    # the anchor being decoded, is not part of a motif the anchor can complete
    same_chain = chain_idx[safe_idx] == chain_idx[t][None, None, None, :]
    in_range = (idx >= 0) & (idx < L) & same_chain

    gathered = jnp.take_along_axis(
        jnp.broadcast_to(match[:, None, :, :], (M, K, K, L)),
        safe_idx,
        axis=3,
    )
    present = jnp.where(in_range, gathered, 0.0)

    # a member is never conditioned on itself, and padding is neutral
    neutral = (jnp.eye(K, dtype=bool)[None] | (active[:, None, :] == 0))
    present = jnp.where(neutral[..., None], 1.0, present)

    completes = jnp.prod(present, axis=2)                      # [M, K(j), C]
    strength = weight[:, None] * penalise * active             # [M, K]
    return -jnp.einsum("mjc,mj,mja->ca", completes, strength, allowed)


def count_motifs(seq: str, motifs: Sequence[Motif]) -> Dict[str, int]:
    """Occurrences of each motif in a finished sequence. Scoring/test helper."""
    counts = {}
    for motif in motifs:
        ind = {k: residue_indicator(m.residues, STANDARD_AA)
               for k, m in enumerate(motif.members)}
        span = max(m.offset for m in motif.members)
        n = 0
        for i in range(len(seq) - span):
            ok = True
            for k, member in enumerate(motif.members):
                aa = seq[i + member.offset]
                j = STANDARD_AA.find(aa)
                if j < 0 or ind[k][j] == 0:
                    ok = False
                    break
            n += int(ok)
        counts[motif.name] = n
    return counts
