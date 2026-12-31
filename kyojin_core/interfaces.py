"""Spec v2 in one import: every cross-WP interface of kyojin_core. See SPEC_V2.md for who implements what."""
from kyojin_core.backend import METHOD_FEATURE, ROW_LIMIT, Backend, BlockUnsupported, get_backend, register, shape_class  # noqa: F401  C1 C2 C3
from kyojin_core.blocks import FEATURES, Feature, owner_of, register_feature  # noqa: F401  features -> blocks, weight slot owners
from kyojin_core.graph import CATALOG, BlockSpec, Executor, Graph, Node, build  # noqa: F401  B1: THE catalog + graph IR
from kyojin_core.config import AttnSpec, FFNSpec, KVLayout, LayerSpec, ModelConfig, RopeSpec, register_config_hook  # noqa: F401  B1 B2
from kyojin_core.device import Device, get as get_device, set_device  # noqa: F401  A1 / backends
from kyojin_core.runner import CheckRunner, Runner, SpecRunner, as_check_runner  # noqa: F401  B1 -> A1 A5 B2
from kyojin_core.server.api import EngineAPI, Handle, MemoryBudgetExceeded, PromptTooLong, Sampling, SessionRefused  # noqa: F401  A1 -> A2
from kyojin_core.spec.drafters import Drafter  # noqa: F401  A5
from kyojin_core.spec.round import BatchedVerify, SpecTarget  # noqa: F401  A5
from kyojin_core.weights.names import NameTable, load_table  # noqa: F401  B3
