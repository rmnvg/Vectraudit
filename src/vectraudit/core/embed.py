"""Optional text -> vector embedders for text queries."""

from __future__ import annotations

import atexit
import contextlib
import importlib.util
import multiprocessing
import sys
import threading
from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt

TEXT_HINT = 'Text queries need sentence-transformers: `pip install "vectraudit[text]"`.'

Embedder = Callable[[str], npt.ArrayLike]


class EmbedderUnavailableError(ImportError):
    """sentence-transformers is required but not installed."""

    def __init__(self) -> None:
        super().__init__(f"sentence-transformers is not installed. {TEXT_HINT}")
        self.hint = TEXT_HINT


def text_embedder(model_name: str, *, normalize: bool) -> Embedder:
    """A sentence-transformers embedder that is safe to use beside FAISS.

    On macOS, FAISS and torch each ship an OpenMP runtime, and the second one to run
    parallel code aborts the process (``OMP: Error #15``), whatever the import order. There
    the model runs in a child process that never loads FAISS; elsewhere, and when a test has
    put a stand-in ``sentence_transformers`` module in place, it runs in this process.
    """
    if sys.platform == "darwin" and _real_sentence_transformers():
        return _ProcessEmbedder(model_name, normalize)
    return sentence_transformer_embedder(model_name, normalize=normalize)


def _real_sentence_transformers() -> bool:
    if "sentence_transformers" in sys.modules:  # imported already, or a test's stand-in
        return getattr(sys.modules["sentence_transformers"], "__file__", None) is not None
    return importlib.util.find_spec("sentence_transformers") is not None


def _serve_embeddings(conn: Any, model_name: str, normalize: bool) -> None:
    """Child process: load the model, then embed each text received until told to stop."""
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        conn.send(("missing", ""))
        return
    try:
        model: Any = SentenceTransformer(model_name)
    except Exception as e:  # any load failure is reported to the parent, not raised here
        conn.send(("error", f"{type(e).__name__}: {e}"))
        return
    conn.send(("ready", ""))
    while True:
        try:
            text = conn.recv()
        except EOFError:
            return
        if text is None:
            return
        try:
            vec = model.encode([text], normalize_embeddings=normalize, convert_to_numpy=True)
            conn.send(("ok", np.asarray(vec[0], dtype=np.float32).tobytes()))
        except Exception as e:  # reported per call; the model stays loaded
            conn.send(("error", f"{type(e).__name__}: {e}"))


class _ProcessEmbedder:
    """``text -> float32 vector``, computed by a sentence-transformers child process."""

    def __init__(self, model_name: str, normalize: bool) -> None:
        context = multiprocessing.get_context("spawn")
        self._conn, child = context.Pipe()
        self._process = context.Process(
            target=_serve_embeddings, args=(child, model_name, normalize), daemon=True
        )
        self._process.start()
        child.close()
        self._lock = threading.Lock()
        self.__name__ = f"sentence_transformer[{model_name}]"
        try:
            status, detail = self._conn.recv()
        except EOFError:
            status, detail = "error", "the embedding process exited while loading the model"
        if status == "missing":
            self.close()
            raise EmbedderUnavailableError()
        if status != "ready":
            self.close()
            raise RuntimeError(f"Could not load embedding model {model_name!r}: {detail}")
        atexit.register(self.close)

    def __call__(self, text: str) -> npt.NDArray[np.float32]:
        with self._lock:
            self._conn.send(text)
            status, payload = self._conn.recv()
        if status != "ok":
            raise RuntimeError(f"Embedding failed: {payload}")
        out: npt.NDArray[np.float32] = np.frombuffer(payload, dtype=np.float32).copy()
        return out

    def close(self) -> None:
        with contextlib.suppress(OSError, ValueError, BrokenPipeError):
            self._conn.send(None)
        self._process.join(timeout=5)
        if self._process.is_alive():
            self._process.kill()


def sentence_transformer_embedder(model_name: str, *, normalize: bool) -> Embedder:
    """Load a sentence-transformers model and return ``text -> float32 vector``.

    Loading imports torch and may download the model, so call it off the request path.
    """
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as e:
        raise EmbedderUnavailableError() from e
    model: Any = SentenceTransformer(model_name)

    def embed(text: str) -> npt.NDArray[np.float32]:
        vec = model.encode([text], normalize_embeddings=normalize, convert_to_numpy=True)
        return np.asarray(vec[0], dtype=np.float32)

    embed.__name__ = f"sentence_transformer[{model_name}]"
    return embed


def looks_normalized(
    vectors: npt.ArrayLike, sample: int = 1000, tol: float = 1e-3, seed: int = 0
) -> bool:
    """True if (a seeded sample of) the vectors all have unit L2 norm.

    Used to decide whether text-query embeddings should be normalised to match.
    """
    x = np.asarray(vectors)
    if len(x) == 0:
        return False
    rows = np.random.default_rng(seed).choice(len(x), size=min(sample, len(x)), replace=False)
    norms = np.linalg.norm(x[rows].astype(np.float64), axis=1)
    return bool(np.all(np.abs(norms - 1.0) <= tol))
