"""Seed sequences for warm-starting a de novo binder trajectory.

A BindCraft trajectory normally begins from a random sequence. This module supplies an
alternative starting point: a binder sequence that a faster generator, such as RFdiffusion
followed by ProteinMPNN, has already produced for the same target.

The seed reaches AlphaFold2 only as a sequence. No structure is templated and nothing is
supervised toward the seed, so the trajectory is free to move away from it. That is the
distinction from ``bindcraft_partial`` and ``bindcraft_redesign``, which supply the seed's
coordinates as both the template input and the distogram target and therefore hold the
input in place.

Off unless ``seed_sequences_fasta`` names a file.
"""

import os


class SeedPool:
    """Binder sequences read from a FASTA, handed out one per trajectory.

    Trajectories are served round-robin rather than at random, so a pool of N seeds is
    covered evenly by N trajectories and a run can be compared design-for-design against
    the pool it started from.

    A run spread over parallel tasks is a separate process per task, each with its own
    trajectory counter starting at 1. Left alone every task walks the pool from the first
    entry, so the tasks draw the same seeds as each other and the arm's effective pool
    shrinks from the size of the FASTA to the number of trajectories ONE task runs --
    further the harder the arm is parallelised, which is the opposite of what more GPUs
    should buy. Nothing repeats inside a task, so the round-robin looks correct in a
    single task's log and the loss is only visible across tasks.

    ``slice_index`` and ``slice_count`` partition the pool between the tasks instead:
    task i of n owns a contiguous stretch and never touches another task's. The launcher
    sets them from the array task id and the array size. The defaults, 0 of 1, hand the
    whole pool to a single task, which is the previous behaviour and was already correct
    for an unparallelised run.

    A task that runs more trajectories than its stretch holds wraps within its own
    stretch, so seeds repeat inside that task while the arm as a whole still covers the
    pool.
    """

    def __init__(self, fasta_path, slice_index=0, slice_count=1):
        self.path = fasta_path
        ids, seqs = self._read_fasta(fasta_path)
        if not seqs:
            raise ValueError(f"seed_sequences_fasta contains no sequences: {fasta_path}")

        self.slice_index, self.slice_count = int(slice_index), int(slice_count)
        if self.slice_count < 1 or not 0 <= self.slice_index < self.slice_count:
            raise ValueError(
                f"seed pool slice {self.slice_index} of {self.slice_count} is not a "
                f"partition: expected count >= 1 and 0 <= index < count")

        self.pool_size = len(seqs)
        if self.slice_count > self.pool_size:
            # More tasks than seeds. A contiguous partition would leave some tasks with
            # nothing, so deal one seed to each instead: a seed shared by two tasks is
            # better than a task silently falling back to an unseeded start.
            j = self.slice_index % self.pool_size
            self.ids, self.seqs = [ids[j]], [seqs[j]]
        else:
            lo = (self.slice_index * self.pool_size) // self.slice_count
            hi = ((self.slice_index + 1) * self.pool_size) // self.slice_count
            self.ids, self.seqs = ids[lo:hi], seqs[lo:hi]

    @staticmethod
    def _read_fasta(path):
        if not os.path.isfile(path):
            raise FileNotFoundError(f"seed_sequences_fasta not found: {path}")
        ids, seqs, cur_id, cur = [], [], None, []
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                if line.startswith(">"):
                    if cur_id is not None:
                        ids.append(cur_id)
                        seqs.append("".join(cur))
                    cur_id, cur = line[1:].split()[0] if len(line) > 1 else f"seed{len(ids)}", []
                else:
                    cur.append(line.upper())
        if cur_id is not None:
            ids.append(cur_id)
            seqs.append("".join(cur))
        keep = [(i, s) for i, s in zip(ids, seqs, strict=False) if s]
        return [i for i, _ in keep], [s for _, s in keep]

    def __len__(self):
        return len(self.seqs)

    def for_trajectory(self, trajectory_n):
        """Return (seed_id, sequence) for a 1-based trajectory number."""
        i = (int(trajectory_n) - 1) % len(self.seqs)
        return self.ids[i], self.seqs[i]

    def describe(self):
        lengths = [len(s) for s in self.seqs]
        where = ""
        if self.slice_count > 1:
            where = (f", slice {self.slice_index + 1} of {self.slice_count} of a "
                     f"{self.pool_size}-sequence pool")
        return (f"{len(self.seqs)} seed sequences from {self.path}{where}, "
                f"lengths {min(lengths)}-{max(lengths)}")
