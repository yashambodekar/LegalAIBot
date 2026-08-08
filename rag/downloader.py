import hashlib
from pathlib import Path

import requests


DATA_DIR = Path("data/documents")
DATA_DIR.mkdir(
    parents=True,
    exist_ok=True
)


def url_to_filename(url: str) -> str:

    return hashlib.sha256(
        url.encode("utf-8")
    ).hexdigest()[:20] + ".pdf"


def download_pdf(
    url: str
) -> str | None:

    filename = url_to_filename(url)

    path = DATA_DIR / filename

    # Already downloaded
    if path.exists():
        return str(path)

    try:

        response = requests.get(
            url,
            timeout=30,
            headers={
                "User-Agent":
                    "LegalAIBot/1.0"
            }
        )

        response.raise_for_status()

        content_type = (
            response.headers
            .get("content-type", "")
            .lower()
        )

        # Validate actual PDF
        if (
            not response.content
            .startswith(b"%PDF")
            and "pdf" not in content_type
        ):
            print(
                f"Not a PDF: {url}"
            )
            return None

        path.write_bytes(
            response.content
        )

        print(
            f"Downloaded: {path}"
        )

        return str(path)

    except Exception as e:

        print(
            f"Download failed: {url}"
        )

        print(e)

        return None