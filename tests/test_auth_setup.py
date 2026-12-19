from fastapi.testclient import TestClient
from starlette.requests import Request

from backend import auth
from backend.api import main


def test_local_owner_setup_and_login(monkeypatch, tmp_path):
    monkeypatch.setattr(auth, "DB_PATH", tmp_path / "auth.sqlite3")
    auth.initialize_auth_database()
    monkeypatch.setattr(auth, "IS_PRODUCTION", False)
    monkeypatch.setattr(auth, "BOOTSTRAP_TOKEN", "")
    monkeypatch.setenv("JIGU_LOCAL_VIEWER", "1")

    client = TestClient(
        main.app,
        base_url="http://127.0.0.1",
        client=("127.0.0.1", 40000),
    )
    status = client.get("/api/auth/status").json()
    assert status["setup_required"] is True
    assert status["local_development"] is True

    credentials = {
        "username": "local-owner",
        "display_name": "Local Owner",
        "password": "correct horse battery staple",
    }
    setup = client.post("/api/auth/setup", json=credentials)
    assert setup.status_code == 200
    assert setup.json()["user"]["role"] == "owner"
    assert client.get("/api/auth/status").json()["setup_required"] is False

    duplicate = client.post("/api/auth/setup", json=credentials)
    assert duplicate.status_code == 409

    client.cookies.clear()
    login = client.post(
        "/api/auth/login",
        json={"username": credentials["username"], "password": credentials["password"]},
    )
    assert login.status_code == 200
    assert login.json()["user"]["role"] == "owner"
    assert client.get("/api/auth/me").json()["user"]["username"] == "local-owner"

    with auth._db() as connection:
        owners = connection.execute(
            "SELECT COUNT(*) FROM users WHERE role = 'owner'"
        ).fetchone()[0]
        password_hash = connection.execute(
            "SELECT password_hash FROM users WHERE username = 'local-owner'"
        ).fetchone()[0]
    assert owners == 1
    assert password_hash.startswith("pbkdf2_sha256$")


def test_setup_still_requires_token_outside_local_mode(monkeypatch, tmp_path):
    monkeypatch.setattr(auth, "DB_PATH", tmp_path / "auth.sqlite3")
    auth.initialize_auth_database()
    monkeypatch.setattr(auth, "IS_PRODUCTION", True)
    monkeypatch.setattr(auth, "BOOTSTRAP_TOKEN", "configured-production-token")
    monkeypatch.setenv("JIGU_LOCAL_VIEWER", "1")

    client = TestClient(
        main.app,
        base_url="http://127.0.0.1",
        client=("127.0.0.1", 40000),
    )
    assert client.get("/api/auth/status").json()["local_development"] is False
    response = client.post(
        "/api/auth/setup",
        json={
            "username": "production-owner",
            "display_name": "Production Owner",
            "password": "correct horse battery staple",
        },
    )
    assert response.status_code == 403


def test_local_mode_rejects_non_loopback_server_bind(monkeypatch):
    monkeypatch.setattr(auth, "IS_PRODUCTION", False)
    monkeypatch.setenv("JIGU_LOCAL_VIEWER", "1")
    request = Request(
        {
            "type": "http",
            "method": "GET",
            "path": "/api/auth/status",
            "scheme": "http",
            "headers": [(b"host", b"127.0.0.1")],
            "server": ("0.0.0.0", 8000),
            "client": ("127.0.0.1", 40000),
        }
    )
    assert auth.local_viewer_enabled(request) is False
