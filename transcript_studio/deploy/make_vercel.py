"""Write a Vercel project that serves Transcript Studio at a Vercel address, as a front door to the server.

    python transcript_studio/deploy/make_vercel.py https://<your-space>.hf.space

Speech models need more memory and time than a Vercel function allows, so the server runs elsewhere (a
Hugging Face Docker Space, for example). This writes transcript_studio/dist/vercel/vercel.json, which
forwards every request to that server. On the server, set TRANSCRIPT_API_ORIGIN to its own address and
TRANSCRIPT_ALLOW_ORIGINS to the Vercel address, so uploads and the API go straight to the server and are not
limited by Vercel's forwarding (two minutes to answer).
"""

import json
from pathlib import Path
import sys
from urllib.parse import urlsplit

DIST = Path(__file__).resolve().parent.parent / "dist" / "vercel"


def project(server: str) -> dict:
    parts = urlsplit(server.strip())
    if parts.scheme != "https" or not parts.netloc or parts.path not in ("", "/") or parts.query:
        raise ValueError("Give the server's address, such as https://name.hf.space")
    origin = f"https://{parts.netloc}"
    return {"$schema": "https://openapi.vercel.sh/vercel.json",
            "rewrites": [{"source": "/(.*)", "destination": f"{origin}/$1"}]}


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    try:
        config = project(sys.argv[1])
    except ValueError as error:
        sys.exit(str(error))
    DIST.mkdir(parents=True, exist_ok=True)
    (DIST / "vercel.json").write_text(json.dumps(config, indent=2) + "\n")
    print(f"Wrote {DIST / 'vercel.json'}")


if __name__ == "__main__":
    main()
