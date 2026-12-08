import csv
import hashlib
import json
import math
import os
import re
import warnings
from collections import Counter
from io import StringIO
from pathlib import Path
from typing import Any, Protocol

from dotenv import load_dotenv
from pypdf import PdfReader

warnings.filterwarnings(
    "ignore",
    category=DeprecationWarning,
    module=r"ibm_watsonx_ai(\.|$)",
)

load_dotenv()

DATA_DIR = Path(__file__).parent / "data"
MODEL_ID = "ibm/granite-4-h-small"
EMBEDDING_MODEL_ID = "ibm/slate-125m-english-rtrvr-v2"
NOT_FOUND = "Not found in the provided context."
DEFAULT_CHUNK_SIZE = 950
DEFAULT_CHUNK_OVERLAP = 150
_TOKEN_PATTERN = re.compile(r"\b[\w'-]+\b", re.UNICODE)
_SENTENCE_BOUNDARY = re.compile(r"""[.!?]["')\]]*\s+""")
_BLOOM_LEVELS = {
    "Remember",
    "Understand",
    "Apply",
    "Analyze",
    "Evaluate",
    "Create",
}
_BLOOM_VERBS = {
    "Remember": {
        "define", "identify", "label", "list", "name", "recall", "recognize",
        "state",
    },
    "Understand": {
        "classify", "describe", "discuss", "explain", "interpret", "outline",
        "summarize",
    },
    "Apply": {
        "apply", "calculate", "demonstrate", "execute", "implement", "solve",
        "use",
    },
    "Analyze": {
        "analyze", "compare", "contrast", "differentiate", "examine", "inspect",
    },
    "Evaluate": {
        "appraise", "assess", "critique", "evaluate", "justify", "validate",
    },
    "Create": {
        "assemble", "construct", "create", "design", "develop", "formulate",
        "produce",
    },
}
_EMBEDDING_CACHE: dict[tuple[str, str], list[list[float]]] = {}


class EmbeddingClient(Protocol):
    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


def _chunk_page(
    text: str,
    *,
    source: str,
    page_number: int,
    chunk_size: int,
    overlap: int,
) -> list[dict[str, Any]]:
    chunks = []
    start = 0
    while start < len(text):
        target_end = min(start + chunk_size, len(text))
        end = target_end
        if target_end < len(text):
            minimum_end = start + chunk_size // 2
            sentence_ends = [
                match.end()
                for match in _SENTENCE_BOUNDARY.finditer(
                    text, start, target_end
                )
                if match.end() >= minimum_end
            ]
            if sentence_ends:
                end = sentence_ends[-1]
            else:
                boundary = max(
                    text.rfind(" ", start, target_end),
                    text.rfind("\n", start, target_end),
                )
                if boundary > start:
                    end = boundary + 1
                else:
                    next_whitespace = re.search(r"\s", text[target_end:])
                    if next_whitespace:
                        end = target_end + next_whitespace.start()

        chunk_text = text[start:end].strip()
        if chunk_text:
            chunks.append(
                {"text": chunk_text, "source": source, "page": page_number}
            )
        if end >= len(text):
            break
        next_start = max(start + 1, end - overlap)
        next_boundary = re.search(r"\s", text[next_start:end])
        if next_boundary:
            next_start += next_boundary.end()
        start = next_start
    return chunks


def load_pdf_chunks(
    data_dir: Path = DATA_DIR,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[dict[str, Any]]:
    """Extract PDF pages and split them into overlapping source-aware chunks."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be at least zero and smaller than chunk_size.")

    chunks = []
    for pdf_path in sorted(data_dir.glob("*.pdf")):
        reader = PdfReader(str(pdf_path))
        for page_number, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            chunks.extend(
                _chunk_page(
                    text,
                    source=pdf_path.name,
                    page_number=page_number,
                    chunk_size=chunk_size,
                    overlap=overlap,
                )
            )
    return chunks


def _bm25_scores(query: str, chunks: list[dict[str, Any]]) -> list[float]:
    query_terms = set(_TOKEN_PATTERN.findall(query.lower()))
    if not chunks or not query_terms:
        return [0.0] * len(chunks)

    documents = [
        _TOKEN_PATTERN.findall(chunk["text"].lower()) for chunk in chunks
    ]
    document_frequencies = Counter(
        term for document in documents for term in set(document)
    )
    average_length = sum(map(len, documents)) / len(documents) or 1.0
    scores = []
    for document in documents:
        frequencies = Counter(document)
        score = 0.0
        for term in query_terms:
            frequency = frequencies[term]
            if not frequency:
                continue
            inverse_frequency = math.log(
                1
                + (len(documents) - document_frequencies[term] + 0.5)
                / (document_frequencies[term] + 0.5)
            )
            denominator = frequency + 1.5 * (
                1 - 0.75 + 0.75 * len(document) / average_length
            )
            score += inverse_frequency * frequency * 2.5 / denominator
        scores.append(score)
    return scores


def _cosine_similarity(left: list[float], right: list[float]) -> float:
    if len(left) != len(right):
        raise ValueError("Embedding vectors have inconsistent dimensions.")
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if not left_norm or not right_norm:
        return 0.0
    return sum(a * b for a, b in zip(left, right)) / (left_norm * right_norm)


def _get_credentials() -> dict[str, str]:
    api_key = os.getenv("WATSONX_API_KEY")
    project_id = os.getenv("WATSONX_PROJECT_ID")
    if not api_key or not project_id:
        raise RuntimeError(
            "Set WATSONX_API_KEY and WATSONX_PROJECT_ID in your .env file."
        )
    return {
        "apikey": api_key,
        "url": os.getenv("WATSONX_URL", "https://us-south.ml.cloud.ibm.com"),
        "project_id": project_id,
    }


def _get_model() -> Any:
    from ibm_watsonx_ai.foundation_models import ModelInference

    credentials = _get_credentials()
    project_id = credentials.pop("project_id")
    return ModelInference(
        model_id=MODEL_ID,
        credentials=credentials,
        project_id=project_id,
    )


def _get_embeddings() -> EmbeddingClient:
    from ibm_watsonx_ai.foundation_models import Embeddings

    credentials = _get_credentials()
    project_id = credentials.pop("project_id")
    return Embeddings(
        model_id=EMBEDDING_MODEL_ID,
        credentials=credentials,
        project_id=project_id,
    )


class HybridRetriever:
    """Blend BM25 keyword scores and Slate embedding similarity."""

    def __init__(
        self,
        chunks: list[dict[str, Any]],
        embedding_client: EmbeddingClient | None = None,
    ) -> None:
        self.chunks = chunks
        self.embedding_client = embedding_client
        self._document_vectors: list[list[float]] | None = None
        self._embedding_error: str | None = None

    def _chunk_set_key(self) -> str:
        digest = hashlib.sha256()
        for chunk in self.chunks:
            digest.update(
                json.dumps(
                    [chunk.get("source"), chunk.get("page"), chunk["text"]],
                    ensure_ascii=False,
                    separators=(",", ":"),
                ).encode("utf-8")
            )
            digest.update(b"\0")
        return digest.hexdigest()

    def _embed_documents(self) -> None:
        if not self.chunks:
            self._document_vectors = []
            return
        cache_model = (
            EMBEDDING_MODEL_ID
            if self.embedding_client is None
            else f"{type(self.embedding_client).__module__}."
            f"{type(self.embedding_client).__qualname__}:{id(self.embedding_client)}"
        )
        cache_key = (cache_model, self._chunk_set_key())
        try:
            if self.embedding_client is None:
                self.embedding_client = _get_embeddings()
            cached_vectors = _EMBEDDING_CACHE.get(cache_key)
            if cached_vectors is not None:
                self._document_vectors = cached_vectors
                return
            vectors = self.embedding_client.embed_documents(
                [chunk["text"] for chunk in self.chunks]
            )
            if (
                not isinstance(vectors, (list, tuple))
                or len(vectors) != len(self.chunks)
                or any(not isinstance(vector, (list, tuple)) for vector in vectors)
            ):
                raise ValueError(
                    "Slate returned an invalid set of document vectors."
                )
            normalized_vectors = [
                [float(value) for value in vector] for vector in vectors
            ]
            self._document_vectors = normalized_vectors
            _EMBEDDING_CACHE[cache_key] = normalized_vectors
        except Exception as error:
            self._embedding_error = str(error) or type(error).__name__
            self._document_vectors = None
            self.embedding_client = None
            warnings.warn(
                "Semantic embeddings are unavailable; using lexical retrieval "
                f"instead ({self._embedding_error}).",
                RuntimeWarning,
                stacklevel=2,
            )

    def retrieve(
        self, query: str, *, top_k: int = 4
    ) -> list[dict[str, Any]]:
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")
        if not query.strip() or not self.chunks:
            return []
        if self._document_vectors is None and self._embedding_error is None:
            self._embed_documents()
        keyword_scores = _bm25_scores(query, self.chunks)
        max_keyword_score = max(keyword_scores, default=0.0)
        lexical_scores = [
            score / max_keyword_score if max_keyword_score else 0.0
            for score in keyword_scores
        ]
        semantic_scores = [0.0] * len(self.chunks)
        semantic_available = (
            self.embedding_client is not None
            and self._document_vectors is not None
        )
        if semantic_available:
            try:
                query_vector = self.embedding_client.embed_query(query)
                if not isinstance(query_vector, (list, tuple)):
                    raise ValueError("Slate returned an invalid query vector.")
                query_vector = [float(value) for value in query_vector]
                semantic_scores = [
                    _cosine_similarity(query_vector, vector)
                    for vector in self._document_vectors
                ]
            except Exception as error:
                self._embedding_error = str(error) or type(error).__name__
                semantic_available = False
                self.embedding_client = None
                self._document_vectors = None
                warnings.warn(
                    "Semantic embeddings are unavailable; using lexical "
                    f"retrieval instead ({self._embedding_error}).",
                    RuntimeWarning,
                    stacklevel=2,
                )
        normalized_semantic_scores = [
            max(0.0, min(1.0, (score + 1.0) / 2.0))
            for score in semantic_scores
        ]
        combined_scores = [
            (
                0.65 * normalized_semantic_scores[index]
                + 0.35 * lexical_scores[index]
                if semantic_available
                else lexical_scores[index]
            )
            for index in range(len(self.chunks))
        ]
        ordered = sorted(
            range(len(self.chunks)),
            key=lambda index: (-combined_scores[index], index),
        )
        results = []
        for index in ordered[:top_k]:
            results.append(
                {
                    **self.chunks[index],
                    "score": combined_scores[index],
                    "hybrid_score": combined_scores[index],
                    "keyword_score": keyword_scores[index],
                    "semantic_score": semantic_scores[index],
                }
            )
        return results


def retrieve_chunks(
    query: str,
    chunks: list[dict[str, Any]],
    *,
    top_k: int = 4,
    retriever: HybridRetriever | None = None,
) -> list[dict[str, Any]]:
    """Retrieve chunks using BM25 and Slate semantic similarity."""
    active_retriever = retriever or HybridRetriever(chunks)
    return active_retriever.retrieve(query, top_k=top_k)


def _response_text(response: Any) -> str:
    if isinstance(response, str):
        return response.strip()
    if not isinstance(response, dict):
        raise TypeError("Unexpected response type from watsonx.ai chat.")

    choices = response.get("choices")
    if not choices or not isinstance(choices[0], dict):
        raise ValueError("watsonx.ai chat response did not contain a choice.")
    message = choices[0].get("message", {})
    content = message.get("content", "")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        text_parts = [
            item["text"]
            for item in content
            if isinstance(item, dict) and isinstance(item.get("text"), str)
        ]
        return "\n".join(text_parts).strip()
    raise ValueError("watsonx.ai chat response did not contain text content.")


def _json_response(response: Any, *, purpose: str) -> dict[str, Any]:
    text = _response_text(response)
    decoder = json.JSONDecoder()
    for offset, character in enumerate(text):
        if character != "{":
            continue
        try:
            value, _ = decoder.raw_decode(text[offset:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    raise ValueError(f"Granite returned invalid JSON for {purpose}.")


def _citation(chunk: dict[str, Any]) -> str:
    return f"[{chunk['source']}, Page {chunk['page']}]"


def answer_query(
    query: str,
    chunks: list[dict[str, Any]] | None = None,
    *,
    top_k: int = 4,
    retriever: HybridRetriever | None = None,
    retrieved_chunks: list[dict[str, Any]] | None = None,
) -> str:
    """Answer only from hybrid-retrieved PDF context, with page citations."""
    corpus = load_pdf_chunks() if chunks is None else chunks
    matches = (
        retrieved_chunks
        if retrieved_chunks is not None
        else retrieve_chunks(query, corpus, top_k=top_k, retriever=retriever)
    )
    if not matches:
        return NOT_FOUND

    context = "\n\n".join(
        f"{_citation(chunk)}\n{chunk['text']}" for chunk in matches
    )
    messages = [
        {
            "role": "system",
            "content": (
                "Answer only with information explicitly supported by the "
                "provided context. Do not use prior knowledge or infer missing "
                "facts. Cite every factual statement using the source format "
                "[source, Page X]. If the answer is absent, reply exactly: "
                f'"{NOT_FOUND}"'
            ),
        },
        {
            "role": "user",
            "content": f"Context:\n{context}\n\nQuestion: {query}",
        },
    ]
    response = _get_model().chat(
        messages=messages,
        params={"temperature": 0, "max_tokens": 650},
    )
    return _response_text(response)


def _normalize_outcomes(
    outcomes: list[dict[str, Any]] | list[str],
    *,
    include_blooms: bool,
) -> list[dict[str, Any]]:
    normalized = []
    seen_ids = set()
    for outcome in outcomes:
        if isinstance(outcome, str):
            parts = [part.strip() for part in outcome.split("|")]
            if len(parts) < 2:
                raise ValueError(
                    "Each outcome must be formatted as ID | description"
                    + (" | Bloom level." if include_blooms else ".")
                )
            item = {
                "id": parts[0],
                "description": parts[1],
                "blooms_level": parts[2] if len(parts) > 2 else None,
            }
        else:
            item = {
                "id": str(outcome.get("id", "")).strip(),
                "description": str(outcome.get("description", "")).strip(),
                "blooms_level": outcome.get("blooms_level"),
            }
        item["blooms_level"] = (
            str(item["blooms_level"]).strip().title()
            if item.get("blooms_level")
            else None
        )
        if not item["id"] or not item["description"]:
            raise ValueError("Every outcome needs a non-empty ID and description.")
        if item["id"] in seen_ids:
            raise ValueError(f"Duplicate outcome ID: {item['id']}.")
        if include_blooms and item["blooms_level"] not in _BLOOM_LEVELS:
            raise ValueError(
                f"Course outcome {item['id']} needs a valid Bloom's level."
            )
        seen_ids.add(item["id"])
        normalized.append(item)
    if not normalized:
        raise ValueError("At least one outcome definition is required.")
    return normalized


def parse_outcome_definitions(
    text: str, *, include_blooms: bool = False
) -> list[dict[str, Any]]:
    """Parse newline-separated definitions written as ID | description | Bloom."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return _normalize_outcomes(lines, include_blooms=include_blooms)


def _validate_mapping_response(
    payload: dict[str, Any],
    course_outcomes: list[dict[str, Any]],
    program_outcomes: list[dict[str, Any]],
    valid_citations: set[str],
    *,
    fill_missing: bool = False,
) -> list[dict[str, Any]]:
    raw_mappings = payload.get("mappings")
    if not isinstance(raw_mappings, list):
        raise ValueError("Granite matrix response is missing its mappings list.")
    expected = {
        (course["id"], program["id"])
        for course in course_outcomes
        for program in program_outcomes
    }
    validated = {}
    for raw in raw_mappings:
        if not isinstance(raw, dict):
            raise ValueError("Granite returned a malformed mapping entry.")
        course_id = raw.get("course_outcome_id")
        program_id = raw.get("program_outcome_id")
        pair = (course_id, program_id)
        if pair not in expected or pair in validated:
            raise ValueError(f"Granite returned an unexpected mapping pair: {pair}.")
        strength = raw.get("strength")
        if strength == "-":
            strength = None
        if strength is not None and (
            type(strength) is not int or strength not in (1, 2, 3)
        ):
            raise ValueError(f"Invalid mapping strength for {pair}: {strength!r}.")
        blooms = raw.get("blooms_level")
        blooms = str(blooms).strip().title() if blooms else None
        if blooms and blooms not in _BLOOM_LEVELS:
            raise ValueError(f"Invalid Bloom's level for {pair}: {blooms!r}.")
        citations = raw.get("citations", [])
        if not isinstance(citations, list) or any(
            citation not in valid_citations for citation in citations
        ):
            raise ValueError(f"Invalid source citation returned for {pair}.")
        validated[pair] = {
            "course_outcome_id": course_id,
            "program_outcome_id": program_id,
            "strength": strength,
            "blooms_level": blooms,
            "justification": str(raw.get("justification", "")).strip(),
            "citations": citations,
        }
    missing_pairs = expected - validated.keys()
    if missing_pairs and not fill_missing:
        raise ValueError(
            "Granite omitted matrix pairs: "
            + ", ".join(f"{course}/{program}" for course, program in sorted(missing_pairs))
        )
    if fill_missing:
        for course in course_outcomes:
            for program in program_outcomes:
                pair = (course["id"], program["id"])
                if pair not in missing_pairs:
                    continue
                validated[pair] = {
                    "course_outcome_id": course["id"],
                    "program_outcome_id": program["id"],
                    "strength": None,
                    "blooms_level": course.get("blooms_level"),
                    "justification": (
                        "No mapping was returned for this CO–PO/PSO pair."
                    ),
                    "citations": [],
                }
    return list(validated.values())


def audit_mapping_matrix(
    course_outcomes: list[dict[str, Any]],
    program_outcomes: list[dict[str, Any]],
    mappings: list[dict[str, Any]],
) -> list[dict[str, str]]:
    """Flag inflated, Bloom-inconsistent, or unmapped matrix entries."""
    mapping_lookup = {
        (item["course_outcome_id"], item["program_outcome_id"]): item
        for item in mappings
    }
    flags = []
    for course in course_outcomes:
        row = [
            mapping_lookup[(course["id"], program["id"])]["strength"]
            for program in program_outcomes
        ]
        if len(row) > 1 and all(strength == 3 for strength in row):
            flags.append(
                {
                    "code": "all_3_inflation",
                    "severity": "warning",
                    "message": (
                        f"{course['id']} maps at strength 3 to every PO/PSO; "
                        "review for strength inflation."
                    ),
                }
            )
        if all(strength is None for strength in row):
            flags.append(
                {
                    "code": "unmapped_course_outcome",
                    "severity": "warning",
                    "message": f"{course['id']} has no mapped PO/PSO.",
                }
            )
        course_blooms = course.get("blooms_level")
        if course_blooms:
            for program in program_outcomes:
                mapping = mapping_lookup[(course["id"], program["id"])]
                if (
                    mapping["strength"] is not None
                    and mapping["blooms_level"]
                    and mapping["blooms_level"] != course_blooms
                ):
                    flags.append(
                        {
                            "code": "blooms_mismatch",
                            "severity": "warning",
                            "message": (
                                f"{course['id']} → {program['id']} uses Bloom's "
                                f"{mapping['blooms_level']}, but the CO is "
                                f"declared at {course_blooms}."
                            ),
                        }
                    )

    for program in program_outcomes:
        if all(
            mapping_lookup[(course["id"], program["id"])]["strength"] is None
            for course in course_outcomes
        ):
            flags.append(
                {
                    "code": "unmapped_program_outcome",
                    "severity": "warning",
                    "message": f"{program['id']} has no mapped CO.",
                }
            )
    return flags


def generate_mapping_matrix(
    course_definitions: list[dict[str, Any]] | list[str],
    program_definitions: list[dict[str, Any]] | list[str],
    *,
    retriever: HybridRetriever | None = None,
) -> dict[str, Any]:
    """Generate a complete CO-PO/PSO matrix and deterministic assessor flags."""
    course_outcomes = _normalize_outcomes(
        course_definitions, include_blooms=True
    )
    program_outcomes = _normalize_outcomes(
        program_definitions, include_blooms=False
    )
    query = " ".join(
        f"{item['id']} {item['description']}"
        for item in course_outcomes + program_outcomes
    )
    context_chunks = (
        retriever.retrieve(query, top_k=min(8, max(4, len(course_outcomes))))
        if retriever
        else []
    )
    citation_set = {_citation(chunk) for chunk in context_chunks}
    context = "\n\n".join(
        f"{_citation(chunk)}\n{chunk['text']}" for chunk in context_chunks
    ) or "(No matching PDF context was retrieved.)"
    payload = {
        "course_outcomes": course_outcomes,
        "program_outcomes": program_outcomes,
        "context": context,
    }
    messages = [
        {
            "role": "system",
            "content": (
                "You are an NBA accreditation mapping assistant. Use the "
                "provided CO and PO/PSO definitions as the primary basis; use "
                "retrieved excerpts only as supplemental evidence. Return one "
                "mapping for every CO × PO/PSO pair. Strength must be integer "
                "1 (low), 2 (moderate), 3 (high), or null (no defensible link). "
                "Do not inflate strengths. Each mapping must include a concise "
                "justification, Bloom's level, and citations selected only "
                "from the supplied citation labels (or an empty list). Return "
                "JSON only, shaped as "
                '{"mappings":[{"course_outcome_id":"CO1",'
                '"program_outcome_id":"PO1","strength":2,'
                '"blooms_level":"Apply","justification":"...",'
                '"citations":["[file.pdf, Page 1]"]}]}'
            ),
        },
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
    ]
    response = _get_model().chat(
        messages=messages,
        params={"temperature": 0, "max_tokens": 3000},
    )
    mappings = _validate_mapping_response(
        _json_response(response, purpose="CO-PO matrix"),
        course_outcomes,
        program_outcomes,
        citation_set,
    )
    lookup = {
        (item["course_outcome_id"], item["program_outcome_id"]): item["strength"]
        for item in mappings
    }
    matrix = [
        {
            "Course Outcome": course["id"],
            **{
                program["id"]: (
                    lookup[(course["id"], program["id"])]
                    if lookup[(course["id"], program["id"])] is not None
                    else "-"
                )
                for program in program_outcomes
            },
        }
        for course in course_outcomes
    ]
    return {
        "course_outcomes": course_outcomes,
        "program_outcomes": program_outcomes,
        "mappings": mappings,
        "matrix": matrix,
        "flags": audit_mapping_matrix(
            course_outcomes, program_outcomes, mappings
        ),
        "context_chunks": context_chunks,
    }


def generate_and_audit_copo_matrix(
    course_title: str,
    cos_text: str,
    po_pso_text: str,
    chunks: list[dict[str, Any]],
) -> dict[str, Any]:
    """Generate and audit a complete CO-PO/PSO matrix from supplied definitions."""
    if not course_title.strip():
        raise ValueError("Enter a course title.")
    course_outcomes = _normalize_outcomes(
        parse_outcome_definitions(cos_text), include_blooms=False
    )
    program_outcomes = _normalize_outcomes(
        parse_outcome_definitions(po_pso_text), include_blooms=False
    )
    retriever = HybridRetriever(chunks)
    query = (
        f"NBA GAPC v4.0 course outcome mapping {course_title}\n"
        f"{cos_text}\n{po_pso_text}"
    )
    context_chunks = retriever.retrieve(
        query, top_k=min(10, max(4, len(course_outcomes)))
    )
    valid_citations = {_citation(chunk) for chunk in context_chunks}
    context = "\n\n".join(
        f"{_citation(chunk)}\n{chunk['text']}" for chunk in context_chunks
    ) or "(No matching NBA guideline excerpts were retrieved.)"
    payload = {
        "course_title": course_title.strip(),
        "course_outcomes": course_outcomes,
        "program_outcomes": program_outcomes,
        "nba_guidelines": context,
        "citation_labels": sorted(valid_citations),
    }
    messages = [
        {
            "role": "system",
            "content": (
                "You are an NBA GAPC v4.0 course-outcome mapping assessor. "
                "For every CO, identify its primary action verb and Bloom's "
                "cognitive level (Remember, Understand, Apply, Analyze, "
                "Evaluate, Create). Generate exactly one mapping for every "
                "CO × PO/PSO pair. Use 1=low, 2=medium, 3=high, and null for "
                "no defensible mapping. Avoid inflated strengths and ground "
                "decisions in outcome wording; use the guideline excerpts as "
                "reference. Use only supplied citation labels, and do not "
                "invent citations. Return JSON only in this shape: "
                '{"course_outcomes":[{"id":"CO1","action_verb":"design",'
                '"blooms_level":"Create"}],"mappings":[{"course_outcome_id":'
                '"CO1","program_outcome_id":"PO1","strength":2,'
                '"blooms_level":"Create","justification":"...",'
                '"citations":["[file.pdf, Page 1]"]}]}'
            ),
        },
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
    ]
    response = _get_model().chat(
        messages=messages,
        params={"temperature": 0, "max_tokens": 4500},
    )
    result = _json_response(response, purpose="CO-PO/PSO matrix")
    raw_course_outcomes = result.get("course_outcomes")
    if not isinstance(raw_course_outcomes, list):
        raise ValueError("Granite matrix response is missing course outcomes.")
    course_by_id = {outcome["id"]: outcome for outcome in course_outcomes}
    if len(raw_course_outcomes) != len(course_outcomes):
        raise ValueError("Granite returned an incomplete set of course outcomes.")
    for raw in raw_course_outcomes:
        if not isinstance(raw, dict) or raw.get("id") not in course_by_id:
            raise ValueError("Granite returned an unexpected course outcome.")
        blooms_level = str(raw.get("blooms_level", "")).strip().title()
        action_verb = str(raw.get("action_verb", "")).strip()
        if blooms_level not in _BLOOM_LEVELS or not action_verb:
            raise ValueError(
                f"Granite returned invalid Bloom/action-verb data for "
                f"{raw.get('id')}."
            )
        course_by_id[raw["id"]].update(
            {"action_verb": action_verb, "blooms_level": blooms_level}
        )
    if set(course_by_id) != {raw.get("id") for raw in raw_course_outcomes}:
        raise ValueError("Granite returned duplicate course outcome identifiers.")

    mappings = _validate_mapping_response(
        result,
        course_outcomes,
        program_outcomes,
        valid_citations,
        fill_missing=True,
    )
    flags = audit_mapping_matrix(course_outcomes, program_outcomes, mappings)
    lookup = {
        (item["course_outcome_id"], item["program_outcome_id"]): item
        for item in mappings
    }
    for course in course_outcomes:
        verb = re.sub(r"[^a-z]", "", course["action_verb"].lower())
        verb_level = next(
            (
                level
                for level, verbs in _BLOOM_VERBS.items()
                if verb in verbs
            ),
            None,
        )
        if verb_level and verb_level != course["blooms_level"]:
            flags.append(
                {
                    "code": "blooms_verb_mismatch",
                    "severity": "warning",
                    "message": (
                        f"{course['id']} action verb '{course['action_verb']}' "
                        f"typically indicates {verb_level}, not "
                        f"{course['blooms_level']}."
                    ),
                }
            )
        if course["blooms_level"] in {"Remember", "Understand"}:
            for program in program_outcomes:
                mapping = lookup[(course["id"], program["id"])]
                if mapping["strength"] == 3:
                    flags.append(
                        {
                            "code": "blooms_correlation_mismatch",
                            "severity": "warning",
                            "message": (
                                f"{course['id']} ({course['blooms_level']}) has "
                                f"a high-strength mapping to {program['id']}; "
                                "review whether the correlation is justified."
                            ),
                        }
                    )

    matrix = [
        {
            "Course Outcome": course["id"],
            **{
                program["id"]: (
                    lookup[(course["id"], program["id"])]["strength"]
                    if lookup[(course["id"], program["id"])]["strength"]
                    is not None
                    else "-"
                )
                for program in program_outcomes
            },
        }
        for course in course_outcomes
    ]
    summary = (
        f"Generated {len(course_outcomes)} course outcomes across "
        f"{len(program_outcomes)} POs/PSOs "
        f"({len(mappings)} mappings). "
        f"{len(flags)} assessor red flag(s) require review."
        if flags
        else (
            f"Generated {len(course_outcomes)} course outcomes across "
            f"{len(program_outcomes)} POs/PSOs ({len(mappings)} mappings). "
            "No deterministic assessor red flags detected."
        )
    )
    return {
        "course_title": course_title.strip(),
        "course_outcomes": course_outcomes,
        "program_outcomes": program_outcomes,
        "mappings": mappings,
        "matrix": matrix,
        "flags": flags,
        "summary": summary,
        "context_chunks": context_chunks,
    }


def mapping_matrix_csv(report: dict[str, Any]) -> str:
    output = StringIO()
    fields = [
        "Course Outcome",
        *(outcome["id"] for outcome in report["program_outcomes"]),
    ]
    writer = csv.DictWriter(output, fieldnames=fields)
    writer.writeheader()
    writer.writerows(report["matrix"])
    return output.getvalue()


def mapping_matrix_markdown(report: dict[str, Any]) -> str:
    headers = [
        "Course Outcome",
        *(outcome["id"] for outcome in report["program_outcomes"]),
    ]
    lines = [
        "# CO–PO / CO–PSO Mapping Matrix",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in report["matrix"]:
        lines.append("| " + " | ".join(str(row[key]) for key in headers) + " |")
    lines.extend(["", "## Assessor red flags", ""])
    if report["flags"]:
        lines.extend(f"- **{flag['severity']}**: {flag['message']}" for flag in report["flags"])
    else:
        lines.append("No deterministic red flags detected.")
    lines.extend(["", "## Mapping rationale", ""])
    for mapping in report["mappings"]:
        citations = " ".join(mapping["citations"])
        lines.append(
            f"- **{mapping['course_outcome_id']} → "
            f"{mapping['program_outcome_id']}** ({mapping['strength'] or '-'}): "
            f"{mapping['justification']} "
            f"{('Sources: ' + citations) if citations else ''}".rstrip()
        )
    return "\n".join(lines)


def _normalize_audit_items(
    raw_items: Any, valid_citations: set[str], item_type: str
) -> list[dict[str, Any]]:
    if not isinstance(raw_items, list):
        raise ValueError(f"Granite returned invalid {item_type} items.")
    items = []
    for raw in raw_items:
        if isinstance(raw, str):
            item = {"item": raw.strip(), "citations": []}
        elif isinstance(raw, dict):
            item = {
                "item": str(raw.get("item", "")).strip(),
                "citations": raw.get("citations", []),
            }
        else:
            raise ValueError(f"Granite returned a malformed {item_type} item.")
        if not item["item"]:
            raise ValueError(f"Granite returned an empty {item_type} item.")
        if not isinstance(item["citations"], list) or any(
            citation not in valid_citations for citation in item["citations"]
        ):
            raise ValueError(
                f"Granite returned an invalid citation for a {item_type} item."
            )
        items.append(item)
    return items


def _filter_audit_citations(
    raw_items: Any,
    valid_citations: set[str],
    *,
    require_citation: bool = False,
) -> tuple[Any, list[dict[str, Any]]]:
    if not isinstance(raw_items, list):
        return raw_items, []

    filtered_items = []
    unsupported_items = []
    for raw in raw_items:
        if isinstance(raw, str):
            if require_citation:
                unsupported_items.append(
                    {"item": raw.strip(), "citations": []}
                )
            else:
                filtered_items.append(raw)
            continue
        if not isinstance(raw, dict):
            filtered_items.append(raw)
            continue

        citations = raw.get("citations", [])
        if not isinstance(citations, list):
            filtered_items.append(raw)
            continue
        trusted_citations = [
            citation
            for citation in citations
            if isinstance(citation, str) and citation in valid_citations
        ]
        filtered_item = {**raw, "citations": trusted_citations}
        if require_citation and not trusted_citations:
            unsupported_items.append(
                {
                    "item": str(raw.get("item", "")).strip(),
                    "citations": [],
                }
            )
        else:
            filtered_items.append(filtered_item)
    return filtered_items, unsupported_items


def audit_criterion_readiness(
    criterion_topic: str,
    available_records: str,
    chunks: list[dict[str, Any]] | None = None,
    *,
    retriever: HybridRetriever | None = None,
) -> dict[str, Any]:
    """Assess evidence readiness against a criterion using retrieved PDF context."""
    if not criterion_topic.strip():
        raise ValueError("Enter a criterion to audit.")
    if not available_records.strip():
        raise ValueError("Enter the department records available for review.")

    active_retriever = retriever or HybridRetriever(
        load_pdf_chunks() if chunks is None else chunks
    )
    context_chunks = active_retriever.retrieve(
        f"{criterion_topic}\n{available_records}", top_k=6
    )
    valid_citations = {_citation(chunk) for chunk in context_chunks}
    context = "\n\n".join(
        f"{_citation(chunk)}\n{chunk['text']}" for chunk in context_chunks
    ) or "(No relevant PDF excerpts were retrieved.)"
    payload = {
        "criterion": criterion_topic.strip(),
        "department_available_records": available_records.strip(),
        "retrieved_pdf_context": context,
    }
    messages = [
        {
            "role": "system",
            "content": (
                "Audit accreditation evidence conservatively. Only mark an "
                "item verified when it is supported by both the stated "
                "department records and the retrieved PDF context. Do not "
                "invent evidence or citations. Classify unsupported or "
                "incomplete evidence as missing or weak. Every verified or "
                "weak item must cite one or more exact labels from the "
                "retrieved context; missing items should use an empty "
                "citations list. Give practical corrective actions. Return "
                "JSON only with readiness_score (integer 0-100), "
                "verified_items, missing_items, weak_items, corrective_actions. "
                "Each item is {item: string, citations: [citation labels]}."
            ),
        },
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
    ]
    response = _get_model().chat(
        messages=messages,
        params={"temperature": 0, "max_tokens": 2200},
    )
    result = _json_response(response, purpose="criterion readiness audit")
    score = result.get("readiness_score")
    if type(score) is not int or not 0 <= score <= 100:
        raise ValueError("Granite returned an invalid readiness score.")
    verified_raw, unverified_verified = _filter_audit_citations(
        result.get("verified_items"),
        valid_citations,
        require_citation=True,
    )
    weak_raw, unverified_weak = _filter_audit_citations(
        result.get("weak_items"),
        valid_citations,
        require_citation=True,
    )
    missing_raw, _ = _filter_audit_citations(
        result.get("missing_items"), valid_citations
    )
    verified_items = _normalize_audit_items(
        verified_raw, valid_citations, "verified"
    )
    missing_items = _normalize_audit_items(missing_raw, valid_citations, "missing")
    missing_items.extend(
        _normalize_audit_items(
            unverified_verified + unverified_weak,
            valid_citations,
            "missing",
        )
    )
    weak_items = _normalize_audit_items(
        weak_raw, valid_citations, "weak"
    )
    corrective_actions = result.get("corrective_actions")
    if not isinstance(corrective_actions, list) or any(
        not isinstance(action, str) for action in corrective_actions
    ):
        raise ValueError("Granite returned invalid corrective actions.")
    if (unverified_verified or unverified_weak) and not any(
        "source-backed evidence" in action.lower()
        for action in corrective_actions
    ):
        corrective_actions.append(
            "Verify source-backed evidence for items without matching citations."
        )
    return {
        "criterion": criterion_topic.strip(),
        "readiness_score": score,
        "readiness_percentage": score,
        "verified_items": verified_items,
        "missing_items": missing_items,
        "weak_items": weak_items,
        "corrective_actions": corrective_actions,
        "context_chunks": context_chunks,
    }


def criterion_audit_markdown(report: dict[str, Any]) -> str:
    lines = [
        f"# Criterion Readiness Audit: {report['criterion']}",
        "",
        f"**Readiness score:** {report['readiness_score']} / 100",
    ]
    for heading, key in (
        ("Verified evidence", "verified_items"),
        ("Missing evidence", "missing_items"),
        ("Weak evidence", "weak_items"),
    ):
        lines.extend(["", f"## {heading}", ""])
        items = report[key]
        if not items:
            lines.append("None identified.")
        for item in items:
            citations = " ".join(item["citations"])
            lines.append(f"- {item['item']}{(' — ' + citations) if citations else ''}")
    lines.extend(["", "## Corrective actions", ""])
    lines.extend(
        f"- {action}" for action in report["corrective_actions"]
    )
    return "\n".join(lines)


def check_mapping_alignment(
    course_outcome: str,
    program_outcome: str,
    strength: int | None,
    blooms_level: str | None,
    justification: str,
) -> dict[str, Any]:
    """Validate a CO-PO/CO-PSO mapping and flag weak or unmapped outcomes."""
    if strength is not None and strength not in (1, 2, 3):
        raise ValueError("Mapping strength must be 1, 2, 3, or None.")

    normalized_blooms = blooms_level.strip().title() if blooms_level else None
    if normalized_blooms and normalized_blooms not in _BLOOM_LEVELS:
        raise ValueError(
            "Bloom's level must be Remember, Understand, Apply, Analyze, "
            "Evaluate, or Create."
        )

    unmapped = strength is None
    weak = strength == 1
    return {
        "course_outcome": course_outcome,
        "program_outcome": program_outcome,
        "mapping_strength": None if unmapped else strength,
        "blooms_level": normalized_blooms,
        "justification": justification.strip(),
        "status": "unmapped" if unmapped else "weak" if weak else "aligned",
        "flagged": unmapped or weak,
    }


def main() -> None:
    chunks = load_pdf_chunks()
    if not chunks:
        print(f"No extractable text found in PDF files under {DATA_DIR}.")
        return
    retriever = HybridRetriever(chunks)
    print(f"Loaded {len(chunks)} text chunks. Ask a question (or type 'quit').")
    while True:
        query = input("\nQuestion: ").strip()
        if query.lower() in {"quit", "exit"}:
            break
        if query:
            print(answer_query(query, chunks, retriever=retriever))


if __name__ == "__main__":
    main()
