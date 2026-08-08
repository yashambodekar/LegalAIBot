import re
from datetime import datetime, timezone
from urllib.parse import urlparse


# ============================================================
# OFFICIAL / AUTHORITATIVE DOMAINS
# ============================================================

OFFICIAL_DOMAINS = {
    # Central Government
    "indiacode.nic.in",
    "morth.nic.in",
    "parivahan.gov.in",

    # Maharashtra
    "maharashtra.gov.in",
    "transport.maharashtra.gov.in",
    "mahapolice.gov.in",
    "punepolice.gov.in",

    # Indian Railways
    "indianrailways.gov.in",

    # Other useful government domains
    "gov.in",
    "nic.in",
}


# Domains that are authoritative but not necessarily
# the primary source for every legal question.
SECONDARY_AUTHORITY_DOMAINS = {
    "prsindia.org",
    "legislative.gov.in",
}


# ============================================================
# LEGAL KEYWORDS
# ============================================================

LEGAL_KEYWORDS = {
    "act",
    "acts",
    "rule",
    "rules",
    "regulation",
    "regulations",
    "notification",
    "notifications",
    "circular",
    "order",
    "gazette",
    "section",
    "sections",
    "offence",
    "offences",
    "offense",
    "penalty",
    "penalties",
    "fine",
    "fines",
    "punishment",
    "licence",
    "license",
    "law",
    "laws",
}


# ============================================================
# URL NORMALIZATION
# ============================================================

def clean_url(url: str) -> str:
    """
    Normalize URLs returned by Tavily.

    Handles cases such as:

    [https://example.com](https://example.com)
    """

    if not url:
        return ""

    # Extract URL from markdown
    match = re.search(
        r"https?://[^\s\]\)]+",
        url
    )

    if match:
        url = match.group(0)

    return url.rstrip(").,;")


def get_domain(url: str) -> str:

    url = clean_url(url)

    if not url:
        return ""

    try:

        parsed = urlparse(url)

        return (
            parsed.netloc
            .lower()
            .split(":")[0]
        )

    except Exception:

        return ""


# ============================================================
# DOMAIN AUTHORITY
# ============================================================

def is_official_domain(domain: str) -> bool:

    if not domain:
        return False

    # Exact official domain
    if domain in OFFICIAL_DOMAINS:
        return True

    # Subdomains of official domains
    #
    # Example:
    # ner.indianrailways.gov.in
    # nr.indianrailways.gov.in
    # contents.irctc.co.in -> NOT automatically official
    #

    for official in OFFICIAL_DOMAINS:

        if domain.endswith(
            "." + official
        ):

            return True

    return False


def calculate_authority(
    url: str,
    title: str
):

    domain = get_domain(url)

    # ------------------------------------------
    # Official Government
    # ------------------------------------------

    if is_official_domain(domain):

        return (
            100,
            "OFFICIAL_GOVERNMENT"
        )

    # ------------------------------------------
    # Secondary legal authority
    # ------------------------------------------

    if domain in SECONDARY_AUTHORITY_DOMAINS:

        return (
            70,
            "SECONDARY_AUTHORITY"
        )

    # ------------------------------------------
    # Recognizable authority in domain/title
    # ------------------------------------------

    authority_words = [
        "government",
        "ministry",
        "transport",
        "railway",
        "police",
        "court",
        "tribunal",
        "commission",
        "authority",
        "department",
        "regulator",
    ]

    text = (
        domain
        + " "
        + title.lower()
    )

    matches = sum(
        word in text
        for word in authority_words
    )

    if matches >= 2:

        return (
            50,
            "POSSIBLE_AUTHORITY"
        )

    if matches == 1:

        return (
            35,
            "SECONDARY_AUTHORITY"
        )

    return (
        20,
        "SECONDARY"
    )


# ============================================================
# TOKENIZATION
# ============================================================

def tokenize(text: str):

    if not text:
        return set()

    return set(
        re.findall(
            r"\b[a-zA-Z0-9]{3,}\b",
            text.lower()
        )
    )


# ============================================================
# TOPIC RELEVANCE
# ============================================================

def calculate_topic_relevance(
    title: str,
    content: str,
    query: str
):

    title_tokens = tokenize(title)

    content_tokens = tokenize(content)

    query_tokens = tokenize(query)

    if not query_tokens:
        return 0

    # ------------------------------------------
    # Content overlap
    # ------------------------------------------

    content_matches = (
        query_tokens
        & content_tokens
    )

    content_score = (
        len(content_matches)
        / len(query_tokens)
    ) * 100

    # ------------------------------------------
    # Title overlap gets higher importance
    # ------------------------------------------

    title_matches = (
        query_tokens
        & title_tokens
    )

    title_score = (
        len(title_matches)
        / len(query_tokens)
    ) * 100

    # ------------------------------------------
    # Phrase relevance
    # ------------------------------------------

    query_clean = " ".join(
        query.lower().split()
    )

    title_clean = " ".join(
        title.lower().split()
    )

    content_clean = " ".join(
        content.lower().split()
    )

    phrase_score = 0

    # Check important multi-word phrases
    words = query_clean.split()

    if len(words) >= 2:

        for i in range(
            len(words) - 1
        ):

            phrase = (
                words[i]
                + " "
                + words[i + 1]
            )

            if phrase in title_clean:

                phrase_score += 20

            elif phrase in content_clean:

                phrase_score += 10

    phrase_score = min(
        phrase_score,
        100
    )

    # ------------------------------------------
    # Final relevance
    # ------------------------------------------

    relevance = (
        title_score * 0.45
        + content_score * 0.40
        + phrase_score * 0.15
    )

    return min(
        relevance,
        100
    )


# ============================================================
# TAVILY RELEVANCE
# ============================================================

def calculate_tavily_relevance(
    tavily_score
):

    try:

        return min(
            float(tavily_score) * 100,
            100
        )

    except Exception:

        return 0


# ============================================================
# COMBINED RELEVANCE
# ============================================================

def calculate_combined_relevance(
    title,
    content,
    query,
    tavily_score
):

    topic_score = calculate_topic_relevance(
        title,
        content,
        query
    )

    tavily_score = calculate_tavily_relevance(
        tavily_score
    )

    return (
        topic_score * 0.65
        + tavily_score * 0.35
    )


# ============================================================
# FRESHNESS
# ============================================================

def calculate_freshness(
    published_date
):

    if not published_date:

        # Unknown date should not receive
        # a high freshness score.
        return 30

    try:

        date = datetime.fromisoformat(
            published_date.replace(
                "Z",
                "+00:00"
            )
        )

        # Handle naive datetime
        if date.tzinfo is None:

            date = date.replace(
                tzinfo=timezone.utc
            )

        now = datetime.now(
            timezone.utc
        )

        age_days = (
            now - date
        ).days

    except Exception:

        return 30

    if age_days <= 30:
        return 100

    if age_days <= 90:
        return 90

    if age_days <= 180:
        return 80

    if age_days <= 365:
        return 70

    if age_days <= 730:
        return 50

    if age_days <= 1825:
        return 30

    return 10


# ============================================================
# DOCUMENT SCORE
# ============================================================

def calculate_document_score(
    url: str,
    title: str
):

    url = clean_url(url).lower()

    title = title.lower()

    score = 0

    # PDF
    if url.split("?")[0].endswith(
        ".pdf"
    ):

        score += 60

    # Legal document indicators
    for keyword in LEGAL_KEYWORDS:

        if keyword in title:

            score += 8

    return min(
        score,
        100
    )


# ============================================================
# JURISDICTION
# ============================================================

def calculate_jurisdiction(
    title: str,
    content: str,
    domain: str,
    jurisdiction: str
):

    if not jurisdiction:
        return 50

    jurisdiction = (
        jurisdiction
        .lower()
        .strip()
    )

    text = (
        title.lower()
        + " "
        + content.lower()
        + " "
        + domain.lower()
    )

    # ------------------------------------------
    # Direct jurisdiction mention
    # ------------------------------------------

    if jurisdiction in text:

        return 100

    # ------------------------------------------
    # India-related query
    # ------------------------------------------

    if jurisdiction == "india":

        indian_indicators = [
            ".gov.in",
            ".nic.in",
            "india",
            "indian",
            "maharashtra",
            "indianrailways",
        ]

        if any(
            indicator in text
            for indicator in indian_indicators
        ):

            return 80

    # ------------------------------------------
    # Pune → Maharashtra
    # ------------------------------------------

    if jurisdiction == "pune":

        pune_indicators = [
            "pune",
            "maharashtra",
            ".gov.in",
            "punepolice",
            "mahapolice",
        ]

        if any(
            indicator in text
            for indicator in pune_indicators
        ):

            return 80

    return 0


# ============================================================
# SOURCE SCORE
# ============================================================

def score_source(
    result: dict,
    query: str = "",
    jurisdiction: str = ""
):

    url = clean_url(
        result.get(
            "url",
            ""
        )
    )

    title = result.get(
        "title",
        ""
    )

    content = result.get(
        "content",
        ""
    )

    tavily_score = result.get(
        "score",
        0
    )

    published_date = result.get(
        "published_date"
    )

    domain = get_domain(
        url
    )

    authority, source_type = (
        calculate_authority(
            url,
            title
        )
    )

    relevance = (
        calculate_combined_relevance(
            title,
            content,
            query,
            tavily_score
        )
    )

    freshness = calculate_freshness(
        published_date
    )

    document = calculate_document_score(
        url,
        title
    )

    jurisdiction_score = (
        calculate_jurisdiction(
            title,
            content,
            domain,
            jurisdiction
        )
    )

    is_pdf = (
        url.split("?")[0]
        .lower()
        .endswith(".pdf")
    )

    is_official = is_official_domain(
        domain
    )

    # ========================================================
    # FINAL SCORE
    #
    # Relevance is deliberately strong.
    # We do NOT want an irrelevant official
    # government document outranking a relevant source
    # simply because it is official.
    # ========================================================

    final_score = (

        authority * 0.35

        + relevance * 0.35

        + freshness * 0.10

        + document * 0.10

        + jurisdiction_score * 0.10

    )

    # ------------------------------------------
    # Hard penalty for clearly irrelevant
    # sources.
    # ------------------------------------------

    if relevance < 15:

        final_score *= 0.50

    return {

        **result,

        "url": url,

        "domain": domain,

        "source_type":
            source_type,

        "is_official":
            is_official,

        "is_pdf":
            is_pdf,

        "authority_score":
            round(
                authority,
                2
            ),

        "relevance_score":
            round(
                relevance,
                2
            ),

        "freshness_score":
            round(
                freshness,
                2
            ),

        "document_score":
            round(
                document,
                2
            ),

        "jurisdiction_score":
            round(
                jurisdiction_score,
                2
            ),

        "final_score":
            round(
                final_score,
                2
            )
    }


# ============================================================
# RANK SOURCES
# ============================================================

def rank_sources(
    results: list,
    query: str = "",
    jurisdiction: str = ""
):

    scored = []

    for result in results:

        if not isinstance(
            result,
            dict
        ):

            continue

        scored.append(
            score_source(
                result,
                query,
                jurisdiction
            )
        )

    scored.sort(
        key=lambda source:
            source["final_score"],
        reverse=True
    )

    return scored