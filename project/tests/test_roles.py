"""The role settings in config.py must agree with the gold set's scorer everywhere."""

from __future__ import annotations

import pytest

from hr_gold_set import scoring
from project.config import ROLE_OF_AUDIENCE, ROLES, VISIBLE_TO
from project.pipeline.eval import _ROLE


AUDIENCES = list(scoring.ACCESS_RANK)


def test_every_audience_level_has_its_own_role() -> None:
    """Give each of the four audience levels its own role, in the app and the eval."""
    assert set(ROLE_OF_AUDIENCE) == set(AUDIENCES)
    assert sorted(set(ROLE_OF_AUDIENCE.values())) == sorted(ROLES)
    assert _ROLE == ROLE_OF_AUDIENCE


@pytest.mark.parametrize("asker", AUDIENCES)
@pytest.mark.parametrize("document", AUDIENCES)
def test_filter_matches_the_scorer(asker: str, document: str) -> None:
    """Let a role see a document exactly when the scorer says its asker may."""
    register = {"doc.md": {"audience": document}}
    allowed = scoring.can_see({"access_level": asker}, "doc.md", register)
    role, doc_role = ROLE_OF_AUDIENCE[asker], ROLE_OF_AUDIENCE[document]
    assert (doc_role in VISIBLE_TO[role]) == allowed
