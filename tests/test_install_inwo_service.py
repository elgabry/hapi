from types import SimpleNamespace

from scripts import install_inwo_service


def test_service_account_resolves_primary_group_with_grp(monkeypatch):
    monkeypatch.setattr(
        install_inwo_service.pwd,
        "getpwnam",
        lambda name: SimpleNamespace(pw_name=name, pw_gid=1001),
    )
    monkeypatch.setattr(
        install_inwo_service.grp,
        "getgrgid",
        lambda gid: SimpleNamespace(gr_name=f"group-{gid}"),
    )

    assert install_inwo_service._service_account("operator") == (
        "operator",
        "group-1001",
    )
