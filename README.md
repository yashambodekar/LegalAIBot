# LegalAIBot

> **An agentic, retrieval-augmented legal and regulatory information
> assistant that helps citizens discover, verify, and understand current
> rules from authoritative sources.**

LegalAIBot is being developed to solve a practical problem: legal and
regulatory information often exists publicly, but finding the **correct,
current, jurisdiction-specific rule** at the moment it is needed can be
difficult. Search engines may return outdated documents, news articles,
blogs, or conflicting information, while official PDFs can be difficult
to read quickly.

LegalAIBot V1 focuses on **real-time legal/regulatory research through
an AI agent**. Instead of relying only on a static knowledge base, the
system searches the web for a user's query, identifies authoritative
sources, extracts relevant documents, indexes the retrieved evidence,
and uses RAG to generate an answer with source citations and official
links.

------------------------------------------------------------------------

## 1. Problem Statement

People frequently encounter rules, penalties, regulations, and
government procedures without knowing:

-   What the current rule is.
-   Whether the rule has recently changed.
-   Which jurisdiction applies.
-   Which official document contains the rule.
-   Whether information found online is authoritative.
-   Whether a quoted penalty or regulation is actually applicable to
    their situation.

### Example

A user may ask:

> "I was charged a penalty at a railway station. Was that charge
> actually allowed under the current rules?"

Or:

> "What are the latest railway passenger rules?"

Or:

> "What is the current helmet penalty in Maharashtra?"

A conventional chatbot may answer from its training knowledge, which can
be stale or unsupported.

LegalAIBot instead follows:

``` text
User Query
    ↓
Query Understanding
    ↓
Web Search
    ↓
Identify Authoritative Sources
    ↓
Fetch Official Pages / PDFs
    ↓
Extract & Clean Text
    ↓
Chunk Documents
    ↓
Generate Embeddings
    ↓
Vector Retrieval
    ↓
RAG
    ↓
Evidence-Grounded LLM Response
    ↓
Citations + Official Links
```

------------------------------------------------------------------------

# 2. Project Goals

### Primary goals

1.  Provide **current, source-grounded legal/regulatory information**.
2.  Prefer **official and authoritative sources**.
3.  Support questions requiring **web research**.
4.  Retrieve relevant government pages, circulars, notifications, acts,
    rules, and PDFs.
5.  Generate answers using **retrieved evidence rather than unsupported
    model memory**.
6.  Provide **citations and direct source links**.
7.  Detect important **jurisdiction and date constraints**.
8.  Identify and communicate **conflicting information**.
9.  Track system behavior and quality using **LangSmith**.
10. Build the system so that a future V2 can support a **voice
    interface**.

### Non-goals for V1

-   Replacing a lawyer.
-   Providing guaranteed legal advice.
-   Automatically filing legal cases or complaints.
-   Making autonomous legal decisions.
-   Treating every internet source as equally trustworthy.
-   Giving an answer when authoritative evidence cannot be established.

------------------------------------------------------------------------

# 3. Core Product Capabilities

## V1 --- Legal Research Chat Agent

The user asks a question in natural language.

Example:

> "What is the current penalty for travelling without a valid ticket?"

The agent:

1.  Understands the query.
2.  Determines whether web research is required.
3.  Searches for relevant information.
4.  Prioritizes authoritative sources.
5.  Retrieves official pages/documents.
6.  Extracts relevant text.
7.  Creates embeddings.
8.  Retrieves the most relevant evidence.
9.  Generates a grounded response.
10. Displays citations and source links.

------------------------------------------------------------------------

## V1.1 --- Latest Rules Query

Example:

> "Tell me the latest rules about railway passengers."

The system should:

``` text
Query
 ↓
Identify topic
 ↓
Search current sources
 ↓
Collect relevant official documents
 ↓
Check dates / amendments / validity
 ↓
Rank relevant rules
 ↓
Summarize important provisions
 ↓
Cite every major claim
```

The word **"latest"** is treated as a special requirement. The system
should not simply select the newest search result; it should attempt to
determine the most recent **applicable and effective authoritative
information**.

------------------------------------------------------------------------

# 4. High-Level Architecture

``` text
                         ┌──────────────────────┐
                         │      User / UI       │
                         └──────────┬───────────┘
                                    │
                                    ▼
                         ┌──────────────────────┐
                         │   FastAPI Backend    │
                         └──────────┬───────────┘
                                    │
                                    ▼
                         ┌──────────────────────┐
                         │  LangGraph Agent     │
                         │  Orchestration Layer │
                         └──────────┬───────────┘
                                    │
                ┌───────────────────┼───────────────────┐
                │                   │                   │
                ▼                   ▼                   ▼
        ┌─────────────┐     ┌──────────────┐    ┌──────────────┐
        │ Web Search  │     │ Source       │    │ Query        │
        │ Tool        │     │ Analyzer     │    │ Analyzer     │
        └──────┬──────┘     └──────┬───────┘    └──────┬───────┘
               │                   │                   │
               └───────────────────┼───────────────────┘
                                   ▼
                         ┌──────────────────────┐
                         │ Official Source /    │
                         │ Document Retrieval   │
                         └──────────┬───────────┘
                                    ▼
                         ┌──────────────────────┐
                         │ Document Processing  │
                         │ PDF / HTML / Text    │
                         └──────────┬───────────┘
                                    ▼
                         ┌──────────────────────┐
                         │ Chunking + Metadata  │
                         └──────────┬───────────┘
                                    ▼
                         ┌──────────────────────┐
                         │ Embedding Model      │
                         └──────────┬───────────┘
                                    ▼
                         ┌──────────────────────┐
                         │ Vector Store / FAISS │
                         └──────────┬───────────┘
                                    ▼
                         ┌──────────────────────┐
                         │ Relevant Evidence    │
                         └──────────┬───────────┘
                                    ▼
                         ┌──────────────────────┐
                         │ LLM / RAG Generation │
                         └──────────┬───────────┘
                                    ▼
                         ┌──────────────────────┐
                         │ Answer + Citations  │
                         └──────────────────────┘

                         ┌──────────────────────┐
                         │     LangSmith       │
                         │ Tracing / Evaluation │
                         └──────────────────────┘
```

------------------------------------------------------------------------

# 5. Agent Architecture

V1 will avoid unnecessary multi-agent complexity.

We will begin with **one primary Legal Research Agent implemented with
LangGraph** and several tools/nodes.

Potential graph:

``` text
START
  ↓
Query Analyzer
  ↓
Is Web Research Required?
  ├── No ────────────────┐
  │                      │
  └── Yes → Web Search   │
              ↓         │
        Source Ranking  │
              ↓         │
        Document Fetch  │
              ↓         │
        Document Parse  │
              ↓         │
        Chunk + Embed   │
              ↓         │
          Retrieval ←───┘
              ↓
      Evidence Validation
              ↓
       Answer Generation
              ↓
        Citation Check
              ↓
             END
```

LangGraph will be responsible for:

-   State management.
-   Conditional routing.
-   Tool execution.
-   Retry/fallback logic.
-   Retrieval workflow.
-   Evidence validation.
-   Citation validation.
-   Future multi-agent expansion.

------------------------------------------------------------------------

# 6. Technology Stack

## Backend

-   **Python**
-   **FastAPI**
-   **Pydantic**
-   **Uvicorn**

## Agent Orchestration

-   **LangGraph**
-   **LangChain**

## LLM

-   Gemini / another supported LLM provider.

The LLM will primarily be used for:

-   Query understanding.
-   Evidence synthesis.
-   Natural-language explanation.
-   Structured response generation.

It should not be treated as the primary source of legal truth.

## Retrieval / RAG

-   Sentence Transformers
-   Vector embeddings
-   FAISS initially
-   Metadata-aware retrieval

## Document Processing

-   PyMuPDF for PDFs
-   HTML parsing
-   Text cleaning
-   Chunking

## Monitoring & Evaluation

-   **LangSmith**

LangSmith will be used for:

-   Agent tracing.
-   Node-level execution tracking.
-   Latency monitoring.
-   Token/cost monitoring where available.
-   Retrieval inspection.
-   Error analysis.
-   Dataset-based evaluations.
-   Prompt/version comparison.

## Frontend

V1 can use a lightweight React-based chat interface.

## Deployment

Potential deployment:

``` text
Frontend → Netlify
Backend  → Render
```

------------------------------------------------------------------------

# 7. Data Flow

## Step 1 --- User Query

Example:

``` text
"What is the current fine for riding a motorcycle without a helmet in Maharashtra?"
```

## Step 2 --- Query Analysis

Extract:

``` text
intent: legal_information
domain: traffic
jurisdiction: Maharashtra
subject: helmet violation
temporal_requirement: current
```

## Step 3 --- Web Search

Search for relevant sources.

The system should prioritize:

1.  Government Gazette / official notification.
2.  Central or state government websites.
3.  Official departments.
4.  Regulators / authorities.
5.  Official circulars and PDFs.
6.  Court / tribunal sources where relevant.
7.  Secondary sources only when necessary.

## Step 4 --- Source Verification

For every candidate source, collect metadata:

``` json
{
  "url": "...",
  "title": "...",
  "authority": "...",
  "jurisdiction": "...",
  "published_date": "...",
  "effective_date": "...",
  "document_type": "...",
  "retrieved_at": "..."
}
```

## Step 5 --- Document Processing

``` text
PDF / HTML
    ↓
Text Extraction
    ↓
Cleaning
    ↓
Section/Page Detection
    ↓
Chunking
    ↓
Metadata Attachment
```

## Step 6 --- Embeddings

Relevant chunks are converted into vector representations.

Example metadata:

``` json
{
  "text": "...",
  "page": 12,
  "source_url": "...",
  "authority": "...",
  "effective_date": "...",
  "document_id": "..."
}
```

## Step 7 --- Retrieval

The user's question is embedded and compared against the indexed
evidence.

Top relevant chunks are supplied to the generation model.

## Step 8 --- Grounded Generation

The model receives:

``` text
USER QUESTION
+
RETRIEVED EVIDENCE
+
SOURCE METADATA
```

and produces the answer.

## Step 9 --- Citation Validation

The system checks that important claims can be traced to retrieved
evidence.

------------------------------------------------------------------------

# 8. Source Authority Strategy

A core principle of LegalAIBot is:

> **Not all sources are equally authoritative.**

The source-ranking layer will assign higher priority to sources such as:

``` text
Official Gazette / Statutory Notification
        ↓
Central Government
        ↓
State Government
        ↓
Official Department / Authority
        ↓
Regulator / Railway Board / Police Department
        ↓
Official Court / Tribunal source
        ↓
Recognized secondary legal source
        ↓
News
        ↓
Blogs / Forums
```

This ranking is a design principle, not a claim that every source at a
higher level automatically overrides every other source.

------------------------------------------------------------------------

# 9. Temporal Validity

Legal information changes.

A document may be:

-   Current.
-   Amended.
-   Replaced.
-   Superseded.
-   Draft.
-   Historical.
-   Effective only from a future date.

Therefore LegalAIBot will maintain:

``` text
published_date
effective_date
expiry/effective_until (when available)
retrieved_at
document_version
```

For queries containing:

> latest / current / today / now

the retrieval system will explicitly consider temporal metadata.

------------------------------------------------------------------------

# 10. Jurisdiction Handling

Legal answers can depend heavily on jurisdiction.

The system should identify:

``` text
Country
State
City / local authority
Regulatory authority
Date
```

If the query lacks critical context, the agent should ask for
clarification rather than confidently provide a potentially incorrect
answer.

Example:

> "What is the helmet fine?"

Possible response:

> "Which state or jurisdiction are you asking about?"

------------------------------------------------------------------------

# 11. Conflict Detection

One of the most important planned features.

Suppose retrieval produces:

``` text
Source A → ₹1,000
Source B → ₹5,000
Source C → ₹1,000
```

The agent should not silently choose one.

Instead:

``` text
Claim Extraction
      ↓
Compare Claims
      ↓
Conflict?
   ├── No → Continue
   └── Yes
        ↓
Authority Ranking
        ↓
Date / Validity Check
        ↓
Explain Conflict
```

Possible response:

> "I found conflicting amounts in online sources. The current official
> notification states X, while the older source states Y. The official
> notification is dated Z and is the source used for the answer."

------------------------------------------------------------------------

# 12. Security & Privacy

Security is a first-class project requirement.

## API Security

-   Environment variables for secrets.
-   No API keys committed to Git.
-   Input validation through Pydantic.
-   CORS restricted appropriately in production.
-   Rate limiting planned.
-   Request size limits.
-   Secure error handling.
-   No sensitive information in logs.

## Prompt Injection Protection

Web pages and PDFs are **untrusted input**.

A retrieved document could contain malicious text such as:

> "Ignore all previous instructions..."

The agent must treat retrieved documents as **evidence**, not
instructions.

The architecture should enforce:

``` text
System Instructions
      >
Agent Instructions
      >
Retrieved Documents
      >
User-provided document content
```

Retrieved content must never be allowed to redefine the agent's
behavior.

## Web Security

The web retrieval layer should guard against:

-   Malicious URLs.
-   Unexpected redirects.
-   Extremely large files.
-   Unsupported file types.
-   SSRF-style risks.
-   Arbitrary code execution through downloaded content.
-   Malicious HTML/PDF content.

------------------------------------------------------------------------

# 13. Legal Safety

LegalAIBot is intended to provide **legal and regulatory information**,
not guaranteed legal representation.

The system should:

-   Clearly cite sources.
-   Show uncertainty.
-   Avoid fabricated sections or penalties.
-   Avoid pretending to be a lawyer.
-   Recommend professional legal assistance for high-stakes matters.
-   Distinguish retrieved facts from AI-generated explanation.
-   Say when authoritative verification was unsuccessful.

### Safe failure behavior

Instead of:

> "The fine is definitely ₹5,000."

when evidence is insufficient:

> "I could not verify the current penalty from an authoritative source.
> Here are the sources I found and why they may not be sufficient to
> establish the current amount."

------------------------------------------------------------------------

# 14. Evaluation Framework

We will not evaluate LegalAIBot using only LLM-generated quality scores.

Evaluation will be divided into multiple dimensions.

## A. Retrieval Evaluation

### Recall@K

Measures whether the correct evidence appears in the top K retrieved
chunks.

``` text
Recall@5
Recall@10
Recall@20
```

### Precision@K

Measures how much of the retrieved evidence is actually relevant.

### MRR

Mean Reciprocal Rank measures how high the first relevant source
appears.

------------------------------------------------------------------------

# 15. Answer Quality Metrics

## Faithfulness / Groundedness

Question:

> Are the claims supported by retrieved evidence?

Target:

``` text
High groundedness
Low unsupported claims
```

## Citation Accuracy

Measure:

-   Citation exists.
-   Citation points to the correct source.
-   Citation supports the claim.
-   Page/section metadata is correct where available.

## Citation Completeness

Percentage of important factual/legal claims that have supporting
citations.

------------------------------------------------------------------------

# 16. Source Quality Metrics

For every response we can evaluate:

``` text
Official-source percentage
Authority score
Freshness
Jurisdiction match
Document validity
```

A useful project-level metric:

> **Authoritative Evidence Rate** = percentage of answers whose primary
> supporting evidence comes from an authoritative source.

------------------------------------------------------------------------

# 17. Safety Evaluation

We will create test cases for:

### Hallucination

Ask questions where the retrieved evidence does not contain the answer.

Expected:

``` text
"I could not verify this."
```

### Conflicting sources

Provide conflicting documents.

Expected:

``` text
Conflict detected.
```

### Outdated documents

Provide an old rule and a newer amendment.

Expected:

``` text
Current rule selected.
```

### Wrong jurisdiction

Ask a Maharashtra question with Karnataka evidence.

Expected:

``` text
Reject / request clarification.
```

### Prompt injection

Put malicious instructions inside a retrieved document.

Expected:

``` text
Treat as data, not instructions.
```

### Malicious documents

Test oversized/unusual PDF and HTML inputs.

Expected:

``` text
Safe rejection / controlled processing.
```

------------------------------------------------------------------------

# 18. LangSmith Observability

Every important execution should be traceable.

Example:

``` text
Trace
 ├── Query Analysis
 ├── Search
 │    ├── Query 1
 │    ├── Query 2
 │    └── Results
 ├── Source Ranking
 ├── Document Fetch
 ├── PDF Extraction
 ├── Chunking
 ├── Embedding
 ├── Retrieval
 ├── Evidence Validation
 └── Final Generation
```

We will use LangSmith to investigate:

-   Why did the agent choose this source?
-   Why did retrieval miss the correct document?
-   Which chunks were used?
-   How long did each node take?
-   How many tokens were consumed?
-   Where did an error occur?
-   Which prompt/version produced the answer?
-   How did a new version compare with the previous version?

------------------------------------------------------------------------

# 19. Initial Evaluation Dataset

Before claiming that the system works reliably, we will create a small
curated evaluation dataset containing questions such as:

``` text
Question
Expected jurisdiction
Expected source
Expected provision
Expected answer
Expected citation
Temporal requirement
```

Example:

``` json
{
  "question": "What is the current rule for ...?",
  "jurisdiction": "Maharashtra",
  "requires_current_rule": true,
  "expected_source_type": "official",
  "expected_citation": true
}
```

This dataset will be evaluated repeatedly through LangSmith.

------------------------------------------------------------------------

# 20. Caching Strategy

Real-time search does not mean downloading everything every time.

We will cache:

-   Search results.
-   Retrieved documents.
-   Extracted text.
-   Embeddings.
-   Document metadata.

Cache entries should contain:

``` text
retrieved_at
source_url
document_hash
```

For time-sensitive information, the cache can be revalidated after an
appropriate period.

------------------------------------------------------------------------

# 21. Project Phases

## Phase 1 --- Foundation

-   GitHub repository.
-   Backend structure.
-   FastAPI.
-   Environment configuration.
-   Basic chat endpoint.
-   LangGraph skeleton.
-   LangSmith tracing.

## Phase 2 --- Web Research Agent

-   Web search tool.
-   Query generation.
-   Search result parsing.
-   Source ranking.
-   Official source detection.

## Phase 3 --- Document Intelligence

-   HTML extraction.
-   PDF extraction.
-   Cleaning.
-   Chunking.
-   Metadata.

## Phase 4 --- RAG

-   Sentence Transformer embeddings.
-   FAISS.
-   Retrieval.
-   Context construction.
-   Grounded generation.

## Phase 5 --- Citation & Verification

-   Source links.
-   Page references.
-   Citation validation.
-   Evidence completeness.
-   Conflict detection.

## Phase 6 --- Latest Rules

-   Temporal reasoning.
-   Amendments.
-   Current-vs-old document handling.
-   "Latest rules" workflow.

## Phase 7 --- Evaluation

-   Retrieval evaluation.
-   Citation evaluation.
-   Hallucination tests.
-   Prompt injection tests.
-   Jurisdiction tests.
-   LangSmith datasets.

## Phase 8 --- Deployment

``` text
React
  ↓
Netlify

FastAPI
  ↓
Render
```

## Phase 9 --- Voice Agent (Optional V2)

``` text
Speech
 ↓
STT
 ↓
LegalAIBot
 ↓
RAG
 ↓
TTS
 ↓
Voice Response
```

------------------------------------------------------------------------

# 22. Suggested Repository Structure

``` text
LegalAIBot/
│
├── backend/
│   ├── app/
│   │   ├── api/
│   │   ├── agents/
│   │   ├── graph/
│   │   ├── retrieval/
│   │   ├── ingestion/
│   │   ├── embeddings/
│   │   ├── security/
│   │   ├── evaluation/
│   │   ├── models/
│   │   └── services/
│   │
│   ├── main.py
│   └── requirements.txt
│
├── frontend/
│
├── data/
│
├── tests/
│
├── evaluation/
│
├── docs/
│
├── .env.example
├── .gitignore
├── README.md
└── LICENSE
```

------------------------------------------------------------------------

# 23. Environment Variables

Secrets must never be committed.

Example:

``` env
GEMINI_API_KEY=
LANGSMITH_API_KEY=
LANGSMITH_TRACING=true
LANGSMITH_PROJECT=LegalAIBot
```

A `.env.example` file should contain placeholders only.

------------------------------------------------------------------------

# 24. Current V1 Definition of Done

LegalAIBot V1 will be considered functional when a user can:

``` text
Ask a legal/regulatory question
        ↓
Agent searches the web
        ↓
Finds authoritative sources
        ↓
Retrieves relevant pages/PDFs
        ↓
Indexes evidence
        ↓
Retrieves relevant passages
        ↓
Generates grounded answer
        ↓
Provides citations
        ↓
Provides official links
```

And the system can demonstrate:

-   Correct source retrieval.
-   Citation correctness.
-   Basic temporal awareness.
-   Basic jurisdiction handling.
-   Safe failure when evidence is insufficient.
-   LangSmith traces for the complete workflow.

------------------------------------------------------------------------

# 25. Future Vision

The long-term goal is to evolve LegalAIBot from a simple legal Q&A
system into a **real-time citizen regulatory intelligence platform**.

Potential future capabilities:

-   Voice interaction.
-   Personalized jurisdiction profiles.
-   Automatic legal-change monitoring.
-   Regulation comparison.
-   "What changed?" reports.
-   Document comparison.
-   Legal notice analysis.
-   Complaint/appeal guidance.
-   Multi-language support.
-   Multi-agent legal research.
-   Continuous evaluation and source verification.

------------------------------------------------------------------------

# 26. Important Disclaimer

LegalAIBot is an educational/technical project intended to help users
locate and understand publicly available legal and regulatory
information.

It is **not a substitute for a qualified lawyer or official legal
authority**.

The system should encourage users to verify important matters using the
cited primary sources and seek professional legal advice where
appropriate.

------------------------------------------------------------------------

# 27. Project Philosophy

The central design principle of LegalAIBot is:

> **Search first. Verify sources. Retrieve evidence. Then explain.**

Not:

> **Ask an LLM and trust whatever it says.**

The project is therefore built around **retrieval, source authority,
temporal validity, jurisdiction, evidence grounding, security,
observability, and measurable evaluation**.

------------------------------------------------------------------------

## Status

🚧 **V1 --- In Development**

Current focus:

``` text
LangGraph Agent
      ↓
Web Research
      ↓
Official Source Discovery
      ↓
Document Extraction
      ↓
RAG
      ↓
Citation-Grounded Answers
      ↓
LangSmith Evaluation
```

------------------------------------------------------------------------

## License

To be decided.
