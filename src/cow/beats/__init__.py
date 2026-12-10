"""Vendored BEATs model code (MIT, microsoft/unilm).

Source: https://github.com/microsoft/unilm/tree/master/beats
Files BEATs.py, backbone.py, modules.py are vendored verbatim except for the
edits listed below. The MIT licence text is reproduced in `LICENSE`.

Vendoring edits (relative to the upstream files):
- ``BEATs.py``: ``from backbone import`` -> ``from .backbone import``.
- ``backbone.py``: ``from modules import`` -> ``from .modules import``.
- ``backbone.py`` (``TransformerEncoder.extract_features`` layerdrop loop):
  CoW-local edit (marked ``# CoW-local edit`` in the file) — the per-layer
  ``np.random.random()`` layerdrop draw is now ``if self.training else 1.0`` so
  an eval forward of the frozen W0 does not consume the global numpy RNG state.
"""

from .BEATs import BEATs, BEATsConfig

__all__ = ["BEATs", "BEATsConfig"]
