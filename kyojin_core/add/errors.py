class AddError(Exception):
    """A pipeline step failed; the message is meant for the user."""


class MissingBlockError(AddError):
    def __init__(self, blocks, model_type=""):
        self.blocks = sorted(blocks)
        self.model_type = model_type
        super().__init__(
            "model_type %r needs blocks missing from the catalog: %s. "
            "Write these blocks (and a kernel per device), register them, then re-run `kyojin add`."
            % (model_type, ", ".join(self.blocks)))


class Skip(Exception):
    """A hook cannot run here (missing piece, not a wrong model): the step is reported SKIPPED and the run is INCOMPLETE."""
