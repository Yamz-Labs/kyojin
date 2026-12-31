import os, sys
os.environ.setdefault("KYOJIN_TQ_PARITY", "numpy,cuda")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import pytest
sys.exit(pytest.main(["tests/tq", "-q", "-x", "-p", "no:cacheprovider", "--rootdir", os.path.join(os.path.dirname(__file__), "..")]))
