"""Reconstruction backends. Importing this package registers the built-ins.

``obj3d.reconstruction.__init__`` is developer-owned and does not auto-import
this package yet, so the runner should `import obj3d.reconstruction.backends`
before calling `get_backend`/`available_backends` (request filed with the
developer). Importing a backend module has no heavy side effects: optional GPU
libraries are only imported inside ``run``.
"""

from __future__ import annotations

from . import photogrammetry  # noqa: F401  (registers via @register_backend)

__all__ = ["photogrammetry"]
