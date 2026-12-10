import pytest
@pytest.fixture(autouse=True)
def no_automatic_export_in_unit_tests(monkeypatch):
    monkeypatch.setenv('TOPOGRAPH_FIGURE_LIMIT','-1')
