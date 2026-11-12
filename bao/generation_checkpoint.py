"""Partial-output file that makes `core.generate_dataset` resumable.

A label generation is hours of pool work whose rows used to exist only in
memory until `save_dataset` ran at the very end, so a killed run lost every row.
`GenerationCheckpoint` keeps the finished attempts on disk while the run goes,
and `--resume` (bao/ and shapefit/ `generate_covar_data.py`) continues from it.

What is recorded, and why it is enough to continue exactly
----------------------------------------------------------
`generate_dataset` draws its inputs in rounds: round k is `sampler.draw(n_k)`,
with n_0 = n_samples and n_k = the rows still missing once round k-1 has run in
full. `InputSampler.draw` is deterministic given the seed and the sequence of
batch sizes, so the file stores

* `rounds`: every round's batch size, in order;
* one entry per finished attempt: its (round, position) in the draw order and
  whether the worker accepted it; for an accepted one, its inputs `x`, targets
  `y` and per-row diagnostics.

Resuming replays `sampler.draw(n_k)` for the recorded rounds -- which restores
the sampler's state, prior-sample cursor included -- runs only the positions not
yet attempted, and then carries on drawing new rounds as an uninterrupted run
would. Every replayed draw is checked against the stored inputs of its accepted
row, so a sampler that no longer reproduces the recorded draws is refused
instead of silently mixed in.

The file also records the run's configuration (`run_config`), and a resume
whose configuration differs in any key is refused, naming the keys.

The file is rewritten whole every `every` attempts, at the end of each round
and when the loop exits (including on an exception or Ctrl-C), through a
temporary file and `os.replace`, so a kill at any instant leaves either the
previous file or the new one, never a torn one. At 20000 rows it is a few MB.
"""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

FORMAT = 1

# Arguments that change how a run executes but not which rows it produces.
OPERATIONAL_ARGS = ("workers", "maxtasksperchild", "resume", "checkpoint_every")


def partial_path(save_path: str | os.PathLike, name: str) -> Path:
    """Where the partial file of a run writing `name`'s splits under
    `save_path` lives: beside the `v{N}` directories, which `save_dataset`
    chooses only when the run finishes."""
    return Path(save_path) / f"{name}_partial.npz"


def _normalize(obj):
    """`obj` as it reads back from JSON, so a stored config and a live one
    compare equal exactly when their JSON does (tuples become lists, ...)."""
    return json.loads(json.dumps(obj, sort_keys=True, default=str))


def _code_version() -> Optional[str]:
    """The checkout's HEAD (with '-dirty' for uncommitted changes), or None."""
    here = Path(__file__).resolve().parent
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=here, text=True,
                              capture_output=True, timeout=10, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                               cwd=here, text=True, capture_output=True, timeout=10,
                               check=True).stdout.strip()
    except Exception:
        return None
    return head + ("-dirty" if dirty else "")


class CheckpointMismatch(RuntimeError):
    """A partial file was written by a run with a different configuration."""


class GenerationCheckpoint:
    """The partial file of one `generate_dataset` run.

    `run_config`: the caller's description of the run (the CLI's arguments less
    `OPERATIONAL_ARGS`); `generate_dataset` adds what it is called with (priors,
    constraints, n_samples, seed, the sampler's provenance, ...). Everything in
    it must match for a resume to be accepted.

    `resume=False` refuses to start over an existing partial file: it holds
    finished work, and discarding it is the user's call.
    """

    def __init__(self, path: str | os.PathLike, run_config: Dict | None = None,
                 every: int = 200, resume: bool = False):
        if every < 1:
            raise ValueError(f"checkpoint interval must be >= 1, got {every}")
        self.path = Path(path)
        self.run_config = dict(run_config or {})
        self.every = int(every)
        self.resume = bool(resume)
        self.code_version = _code_version()
        self.config: Dict | None = None
        self._unsaved = 0
        if self.path.exists() and not self.resume:
            raise FileExistsError(
                f"{self.path} holds a previous run's finished rows. Pass --resume "
                "to continue it, or move it aside to start over.")

    # ------------------------------------------------------------------ state
    def bind(self, config: Dict) -> None:
        """Fix the full configuration this run is generating with."""
        self.config = _normalize({**self.run_config, **config})

    def load(self) -> Tuple[List[int], Dict[Tuple[int, int], Optional[dict]]]:
        """(rounds, done) from the partial file, or ([], {}) when there is none.

        `done` maps (round, position) to None for a failed attempt, or to
        {'x': [...], 'y': [...], 'extras': {name: float}} for an accepted one.
        Raises CheckpointMismatch if the file's configuration is not this run's.
        """
        if not self.path.exists():
            if self.resume:
                print(f"--resume: no partial file at {self.path}; starting from scratch.")
            return [], {}
        with np.load(self.path, allow_pickle=False) as z:
            meta = json.loads(str(z["meta"]))
            rounds = [int(n) for n in z["rounds"]]
            rnd, pos, ok = z["done_round"], z["done_pos"], z["done_ok"]
            x, y = z["x"], z["y"]
            diag_keys = list(meta["diag_keys"])
            diag = {k: (z[f"diag_val_{i}"], z[f"diag_has_{i}"])
                    for i, k in enumerate(diag_keys)}
        if meta.get("format") != FORMAT:
            raise CheckpointMismatch(
                f"{self.path} is partial-file format {meta.get('format')}; "
                f"this code reads format {FORMAT}")
        stored = meta["config"]
        if stored != self.config:
            keys = sorted(set(stored) | set(self.config))
            diffs = [f"  {k}: partial file {stored.get(k, '<absent>')!r} "
                     f"!= now {self.config.get(k, '<absent>')!r}"
                     for k in keys if stored.get(k) != self.config.get(k)]
            raise CheckpointMismatch(
                f"refusing to resume {self.path}: it was written by a run with a "
                "different configuration, and mixing the two would make a dataset "
                "that neither run describes:\n" + "\n".join(diffs))
        if meta.get("code_version") != self.code_version:
            print(f"WARNING: {self.path} was written by code {meta.get('code_version')}; "
                  f"resuming with {self.code_version}. Rows from both will be mixed.")
        done: Dict[Tuple[int, int], Optional[dict]] = {}
        j = 0
        for r, p, a in zip(rnd.tolist(), pos.tolist(), ok.tolist()):
            if not a:
                done[(r, p)] = None
                continue
            extras = {k: float(v[j]) for k, (v, has) in diag.items() if has[j]}
            done[(r, p)] = {"x": x[j].tolist(), "y": y[j].tolist(), "extras": extras}
            j += 1
        n_ok = sum(v is not None for v in done.values())
        print(f"Resuming from {self.path}: {len(rounds)} round(s), {len(done)} attempts "
              f"done ({n_ok} accepted, {len(done) - n_ok} failed).")
        return rounds, done

    def tick(self) -> bool:
        """Count one finished attempt; True when a save is due."""
        self._unsaved += 1
        return self._unsaved >= self.every

    def save(self, rounds: List[int], done: Dict[Tuple[int, int], Optional[dict]]) -> None:
        """Rewrite the partial file atomically (temp file + os.replace)."""
        keys = sorted(done)
        acc = [done[k] for k in keys if done[k] is not None]
        diag_keys: List[str] = []
        for row in acc:
            for k in row["extras"]:
                if k not in diag_keys:
                    diag_keys.append(k)
        arrays = {
            "rounds": np.asarray(rounds, dtype=np.int64),
            "done_round": np.asarray([k[0] for k in keys], dtype=np.int64),
            "done_pos": np.asarray([k[1] for k in keys], dtype=np.int64),
            "done_ok": np.asarray([done[k] is not None for k in keys], dtype=bool),
            "x": np.asarray([r["x"] for r in acc], dtype=np.float64).reshape(len(acc), -1),
            "y": np.asarray([r["y"] for r in acc], dtype=np.float64).reshape(len(acc), -1),
        }
        for i, k in enumerate(diag_keys):
            arrays[f"diag_val_{i}"] = np.asarray(
                [r["extras"].get(k, np.nan) for r in acc], dtype=np.float64)
            arrays[f"diag_has_{i}"] = np.asarray([k in r["extras"] for r in acc], dtype=bool)
        meta = {"format": FORMAT, "config": self.config, "diag_keys": diag_keys,
                "code_version": self.code_version}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.name + f".tmp{os.getpid()}")
        with open(tmp, "wb") as fh:
            np.savez(fh, meta=np.array(json.dumps(meta)), **arrays)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, self.path)
        self._unsaved = 0

    def remove(self) -> None:
        """Delete the partial file; call only once the final dataset is saved."""
        try:
            self.path.unlink()
        except FileNotFoundError:
            pass


def finished_dataset(save_path: str | os.PathLike, version: int | None,
                     name: str) -> Optional[Path]:
    """The `v{version}` directory if it already holds `name`'s train split,
    else None. A resumed multi-tracer run (`generate_training_data.sh
    --version N -- --resume`) uses it to skip tracers that finished, whose
    partial file is gone, instead of generating them again over their saved
    splits."""
    if version is None:
        return None
    vdir = Path(save_path) / f"v{version}"
    return vdir if (vdir / f"{name}_train.npz").exists() else None


def run_config_from_args(args, exclude=OPERATIONAL_ARGS) -> Dict:
    """The parsed CLI arguments that decide which rows a run produces."""
    return {k: v for k, v in sorted(vars(args).items()) if k not in exclude}


def add_checkpoint_args(parser) -> None:
    """--resume / --checkpoint-every, shared by the bao and shapefit generators."""
    parser.add_argument(
        "--resume", action="store_true",
        help="Continue the run whose partial file ({name}_partial.npz beside the "
             "v{N} directories) is in the save path: its finished rows are kept "
             "and only the rest are generated. Refused unless every other "
             "argument matches the interrupted run (--workers and "
             "--maxtasksperchild may differ). Without a partial file it starts "
             "from scratch. Without --resume, an existing partial file is an "
             "error rather than silently discarded.")
    parser.add_argument(
        "--checkpoint-every", type=int, default=200,
        help="Rewrite the partial file after this many finished samples "
             "(default 200; also at the end of each round and on exit).")
