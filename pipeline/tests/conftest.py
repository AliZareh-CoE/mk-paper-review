import pytest


@pytest.fixture(autouse=True)
def no_real_paper_store(monkeypatch, tmp_path_factory):
    """Tests never read or fill the configured paper store; test_paper_store.py points these at its own."""
    monkeypatch.delenv("MKPR_PAPER_STORE", raising=False)
    monkeypatch.setenv("MKPR_PAPER_STORE_CONFIG", str(tmp_path_factory.getbasetemp() / "no-paper-store.json"))


@pytest.fixture(autouse=True)
def restore_patched_modules():
    """package_claude.install() replaces functions on pipeline.package and pipeline.deliverables for the whole process."""
    from pipeline import deliverables, package, package_claude
    saved = [(m, dict(vars(m))) for m in (package, deliverables, package_claude)]
    yield
    for module, attrs in saved:
        vars(module).update(attrs)
