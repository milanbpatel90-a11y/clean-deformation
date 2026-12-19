# Authentication and user access setup

This application uses server-side role checks for the FastAPI endpoints and the browser viewer. It does not allow public registration.

## Roles

| Role | Access |
| --- | --- |
| **Owner** | One protected full-access account. Can generate models, use rim calibration, and create/manage all other accounts. |
| **Editor** | Can upload images, generate models, and use rim-detection/calibration endpoints. Cannot manage accounts. |
| **Operator** | Can upload images, generate models, and use the 3D viewer. Cannot manage accounts or use rim calibration. |
| **Viewer** | Read-only access to the 3D viewer and GLB outputs. Cannot submit generation jobs. |

The Owner role is created once during initial setup. The user-management API does not permit an Owner to be demoted, disabled, or replaced through the UI. Only the Owner can create, change, or deactivate other accounts.

## Local setup

1. Copy `.env.example` to `.env` in the repository root.
2. Explicitly enable local development mode and start the API bound to loopback:

   ```powershell
   $env:JIGU_LOCAL_VIEWER = "1"
   uvicorn backend.api.main:app --host 127.0.0.1 --port 8000
   ```

3. Open `http://127.0.0.1:8000/login`. When no Owner exists, create one with a username, display name, and strong password of at least 12 characters, then confirm the password. The username is prefilled as `milanbpatel90-a11y`; change it if you prefer. In this explicit loopback-only mode, no bootstrap token is needed.
4. After setup, the Owner is signed in and redirected to the 3D workspace. Open **Manage users** in the workspace header to create Editor, Operator, and Viewer accounts.

The local token exemption is enabled only when `JIGU_LOCAL_VIEWER=1`, the app is not in production, and the request is received over a loopback-bound server from a loopback client. Do not bind this mode to `0.0.0.0` or a network interface.

The application creates a local `.auth_secret` automatically for development and stores user accounts in `data/auth.sqlite3`. Both are excluded from Git. Keep the database and signing secret backed up and private.

## Production deployment

Set these server-side environment variables before starting the application:

- `APP_ENV=production`
- `AUTH_SECRET_KEY`: a unique random secret with at least 32 characters. Generate with `python -c "import secrets; print(secrets.token_urlsafe(48))"`.
- `AUTH_BOOTSTRAP_TOKEN`: a separate, random one-time setup token. Remove it from the deployment environment after the Owner account has been created.
- `AUTH_COOKIE_SECURE=true`: required when the application is served over HTTPS.
- `AUTH_DB_PATH`: point this to a persistent writable volume, for example `/var/data/auth.sqlite3` if the host mounts a persistent disk at `/var/data`.

**Important:** the user database must live on persistent storage. Do not use an ephemeral container filesystem for production accounts; a redeploy or restart that discards the SQLite file would discard all user accounts. Back up the database regularly. For multiple independent application instances, use a shared production database such as PostgreSQL rather than separate local SQLite files.

Use HTTPS in production. Do not expose `.env`, `.auth_secret`, or the SQLite database through static file hosting. Do not put the Owner password, signing secret, or bootstrap token in source code, GitHub Actions logs, screenshots, or client-side JavaScript.

## Session and security behavior

- Passwords are stored as salted PBKDF2-HMAC-SHA256 hashes (not plaintext).
- Sessions use a signed, HttpOnly cookie with an eight-hour lifetime.
- Cookies use `SameSite=Strict`; production cookies also use the Secure flag.
- Authenticated state-changing requests require the CSRF token header.
- Deformation, measurement, template, output, and rim-detection endpoints enforce access on the server. Hiding a UI control is not treated as authorization.
- `GET /api/health` remains public for deployment health checks. The login status endpoint is public so the login page can determine whether first-run setup is required.
- There is no self-service public sign-up. The Owner creates accounts from `/admin/`.
- Users can change their own password from the workspace header after signing in.

## Main routes

| Route | Access |
| --- | --- |
| `/`, `/login` | Public login entry |
| `/viewer/` | Any signed-in user |
| `/admin/` | Owner only |
| `GET /api/auth/status` | Public setup status |
| `POST /api/auth/setup` | One-time Owner setup; requires a bootstrap token except in explicit loopback-only local development |
| `POST /api/auth/login`, `POST /api/auth/logout` | Authentication |
| `GET /api/auth/me` | Any signed-in user |
| `GET/POST/PATCH /api/admin/users` | Owner only |
| `POST /api/deform*` | Owner, Editor, Operator |
| `/api/rim-detection/*` | Owner, Editor |
| `GET /api/templates`, `GET /api/output/{filename}` | Any signed-in user |

