from pathlib import Path

import pymupdf


def extract_pdf_pages(
    pdf_path: str
):

    document = pymupdf.open(
        pdf_path
    )

    pages = []

    for page_number, page in enumerate(
        document,
        start=1
    ):

        text = page.get_text(
            "text"
        )

        text = text.strip()

        if not text:
            continue

        pages.append({
            "text": text,
            "page": page_number
        })

    document.close()

    return pages


def chunk_page_text(
    text: str,
    chunk_size: int = 1200,
    overlap: int = 200
):

    text = " ".join(
        text.split()
    )

    if len(text) <= chunk_size:
        return [text]

    chunks = []

    start = 0

    while start < len(text):

        end = start + chunk_size

        chunk = text[
            start:end
        ]

        chunks.append(
            chunk
        )

        start = (
            end - overlap
        )

    return chunks


def parse_pdf(
    pdf_path: str,
    metadata: dict
):

    pages = extract_pdf_pages(
        pdf_path
    )

    documents = []

    for page in pages:

        chunks = chunk_page_text(
            page["text"]
        )

        for chunk_index, chunk in enumerate(
            chunks
        ):

            documents.append({

                "text": chunk,

                "metadata": {

                    **metadata,

                    "page": page[
                        "page"
                    ],

                    "chunk": chunk_index

                }
            })

    return documents