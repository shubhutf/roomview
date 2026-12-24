Subset of https://github.com/ByteDance-Seed/Depth-Anything-3 at commit
3d835ec1a5802d64a8b8b15f817a1ab54809bfe4, Apache License 2.0 (see LICENSE).
Changes: only the network code is kept (no Gaussian head, exporters, CLI or apps),
import paths were rewritten, an unused "eval" config resolver was removed, the (training only)
drop-path rates are computed without a tensor, and empty __init__.py files were added.
