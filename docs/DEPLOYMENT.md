# Deployment

## Render (public URL)

1. Push this repository to GitHub.
2. In Render choose **New + > Blueprint** and select the repository. Render reads `render.yaml`, builds the `Dockerfile` and starts the service.
3. When asked for `REVAWARE_API_KEYS`, enter the access key people will type on the sign-in page (choose something memorable but not guessable). `REVAWARE_SECRET` is generated for you.
4. When the build finishes open the service URL: the project page opens, **Try now** leads to the sign-in page, and the key opens the application.
5. Check it: `python scripts/smoke_test.py --url https://<service>.onrender.com --key <your key>`.

The free plan sleeps when idle and forgets sessions on restart, which is fine for a demonstration. For lasting state attach a persistent disk mounted at `/data`.

## Docker on any machine

```bash
cp .env.example .env            # set REVAWARE_API_KEYS
docker compose up --build -d    # http://localhost:8000
```

State (sessions, audit trail) lives in the `revaware-data` volume.

## HTTPS with Caddy

Point a domain at the machine, set `SITE_ADDRESS=your.domain` and `REVAWARE_COOKIE_SECURE=1` in `.env`, then `docker compose --profile https up -d --build`. Caddy obtains and renews the certificate.

## Without Docker

```bash
pip install -r requirements-prod.txt
export REVAWARE_API_KEYS=choose-an-access-key
gunicorn -c gunicorn.conf.py
```

## Live language-model mode (optional)

Set `REVAWARE_LLM=groq` and `GROQ_API_KEY` as environment variables (never commit them). Without a network or quota the application keeps running in offline mode.

## Production notes

* Single host, SQLite state, shared access keys: suitable for demonstrations, pilots and internal tools.
* Set `REVAWARE_COOKIE_SECURE=1` whenever the site is served over HTTPS.
* The failed-sign-in limit is kept in memory per worker.
* Text pasted into the application is treated as trusted; rank sources by authenticity before using the system on untrusted documents.
