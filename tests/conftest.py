"""No test loads a real model: asking for one is an error."""

import pytest

from audio_embed import models


@pytest.fixture(autouse=True, scope="session")
def no_real_models():
    def refuse(name):
        raise RuntimeError(f"a test asked for the real {name} model")

    patch = pytest.MonkeyPatch()
    patch.setattr(models, "load", refuse)
    yield
    patch.undo()
