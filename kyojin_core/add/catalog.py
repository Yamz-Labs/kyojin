"""Catalog hook. Replaced by spec v2 / B1 (block catalog + graph builder) when it lands.

Contract used by the pipeline:
  required_blocks(config) -> set[str]     block names the model needs
  available() -> set[str]                 blocks the catalog has
  build(config) -> graph                  B1 builder
"""
from .errors import MissingBlockError


class Catalog(object):
    def __init__(self, blocks=(), requirements=None, builder=None):
        self._blocks = set(blocks)
        self._req = requirements if requirements is not None else {}
        self._builder = builder

    def available(self):
        return set(self._blocks)

    def required_blocks(self, config):
        r = self._req.get(config["model_type"])
        if callable(r):
            r = r(config)
        if r is None:
            raise MissingBlockError(["<model_type %s: no block recipe>" % config["model_type"]], config["model_type"])
        return set(r)

    def build(self, config):
        if self._builder is None:
            return {"model_type": config["model_type"], "blocks": sorted(self.required_blocks(config))}
        return self._builder(config)


def default_catalog(builder=None, device=None):
    """The spec v2 catalog: blocks = kyojin_core.blocks.FEATURES (or only those with a kernel on `device`),
    requirements = ModelConfig.from_hf(config).blocks() for every model type."""
    from kyojin_core import blocks as B
    from kyojin_core.config import ModelConfig

    class _Req(dict):
        def get(self, _mt, default=None):
            return lambda cfg: ModelConfig.from_hf(cfg).features()

    ids = B.features_with_kernel(device) if device else B.feature_ids()
    return Catalog(ids, _Req(), builder)


def check_blocks(catalog, config):
    need = catalog.required_blocks(config)
    missing = need - catalog.available()
    if missing:
        raise MissingBlockError(missing, config["model_type"])
    return need
