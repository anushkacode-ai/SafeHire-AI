import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import pickle
import threading
import ipaddress
import re
import socket
import math
import json
from urllib.parse import urljoin, urlparse
import joblib

import requests
from bs4 import BeautifulSoup
import fitz  # PyMuPDF
from flask import Flask, make_response, request, render_template, redirect, url_for
from werkzeug.utils import secure_filename
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import load_model
from tensorflow.keras.layers import Dense as TfDense
from tensorflow.keras.layers import Embedding as TfEmbedding
from tensorflow.keras.layers import InputLayer as TfInputLayer
from tensorflow.keras.layers import LSTM as TfLSTM

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024  # 5 MB upload limit
MAX_PDF_PAGES = 20
MAX_EXTRACTED_CHARS = 100_000
REQUEST_TIMEOUT = (4, 10)
USER_AGENT = "SafeHireAI/1.0 (job-posting text analysis)"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TFIDF_PATH = os.path.join(BASE_DIR, "safehire_tfidf.pkl")
MODEL_PATH = os.path.join(BASE_DIR, "safehire_lr.pkl")
THRESHOLD_PATH = os.path.join(BASE_DIR, "safehire_threshold.pkl")

vectorizer = None
model = None
fraud_threshold = 0.2525763890468778
_load_lock = threading.Lock()

class _KerasTokenizerUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == "keras.src.legacy.preprocessing.text":
            try:
                return super().find_class(module, name)
            except ModuleNotFoundError:
                module = "keras.preprocessing.text"
        return super().find_class(module, name)


class _PatchedInputLayer(TfInputLayer):
    def __init__(self, *args, **kwargs):
        if "batch_shape" in kwargs and "batch_input_shape" not in kwargs:
            kwargs["batch_input_shape"] = kwargs.pop("batch_shape")
        kwargs.pop("optional", None)
        super().__init__(*args, **kwargs)


class _PatchedEmbedding(TfEmbedding):
    def __init__(self, *args, **kwargs):
        kwargs.pop("quantization_config", None)
        super().__init__(*args, **kwargs)


class _PatchedDense(TfDense):
    def __init__(self, *args, **kwargs):
        kwargs.pop("quantization_config", None)
        super().__init__(*args, **kwargs)


class _PatchedLSTM(TfLSTM):
    def __init__(self, *args, **kwargs):
        kwargs.pop("quantization_config", None)
        super().__init__(*args, **kwargs)

MAX_SEQUENCE_LENGTH = 200
FRAUD_THRESHOLD = 0.7


def normalize_text(text):
    """Apply the notebook cleaner, then canonicalize layout whitespace for Keras tokenization."""
    if not isinstance(text, str):
        raise TypeError("Job description must be text.")
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    # Keras Tokenizer splits on the literal space character. PDF paragraph
    # separators/newlines otherwise remain embedded inside a token and get lost.
    return re.sub(r"\s+", " ", text.lower()).strip()

def load_assets():
    global vectorizer, model, fraud_threshold

    if vectorizer is not None and model is not None:
        return True

    with _load_lock:
        if vectorizer is not None and model is not None:
            return True

        try:
            vectorizer = joblib.load(TFIDF_PATH)
            model = joblib.load(MODEL_PATH)
            fraud_threshold = float(joblib.load(THRESHOLD_PATH))

            app.logger.info(
                "SafeHire LR model loaded successfully. Threshold=%.6f",
                fraud_threshold
            )

            return True

        except (OSError, ValueError, EOFError, AttributeError, ImportError) as exc:
            app.logger.exception(
                "Could not load SafeHire model assets: %s", exc
            )
            vectorizer = None
            model = None
            return False

    return True



def render_error(message, reason="Please review the input and try again."):
    return render_template(
        "index.html",
        prediction=message,
        probability=None,
        fraud_chance=None,
        reason=reason,
        result="Unavailable",
        score_available=False,
    )


def predict_job_text(text, source_label="Pasted Text", source_url=None):
    """
    Predict whether a job posting is fraudulent using:
    TF-IDF + Logistic Regression

    Returns the same response structure expected by the existing UI.
    """

    if not text or not isinstance(text, str) or not text.strip():
        return {
            "error": "No job posting text was provided."
        }

    # Keep the text close to the format used during TF-IDF training.
    # Do NOT use the old normalize_text() here because it removes
    # digits and punctuation that the new TF-IDF model can use.
    clean_text = re.sub(r"\s+", " ", text).strip()

    if not clean_text:
        return {
            "error": "The extracted job posting text is empty."
        }

    # Limit text size to avoid unnecessarily large requests
    clean_text = clean_text[:MAX_EXTRACTED_CHARS]

    # Load TF-IDF vectorizer + Logistic Regression model
    if not load_assets():
        return {
            "error": (
                "Model files could not be loaded. "
                "Please make sure safehire_tfidf.pkl, "
                "safehire_lr.pkl and safehire_threshold.pkl "
                "are present in the project folder."
            )
        }

    try:
        # Convert text into TF-IDF features
        features = vectorizer.transform([clean_text])

        # Get fraud probability
        fraud_probability = float(
            model.predict_proba(features)[0, 1]
        )

        # Safety check
        if not math.isfinite(fraud_probability):
            return {
                "error": "Model returned an invalid prediction."
            }

        fraud_probability = max(
            0.0, min(1.0, fraud_probability)
        )

        # Apply validation-selected threshold
        is_fraud = fraud_probability >= fraud_threshold

        if is_fraud:
            result = "Fraudulent"
            message = (
                "The model detected patterns associated with "
                "potentially fraudulent job postings."
            )
        else:
            result = "Lower model-indicated risk"
            message = (
                "The model did not detect enough patterns to classify "
                "this posting as fraudulent."
            )

        return {
            "prediction": result,
            "result": result,

            # Percentage shown in the UI
            "probability": round(fraud_probability * 100, 2),
            "fraud_chance": round(fraud_probability * 100, 2),

            # Raw model score
            "model_output": round(fraud_probability, 6),

            # Threshold used by the final model
            "threshold": round(fraud_threshold, 6),

            "score_available": True,

            "source_label": source_label,
            "source_url": source_url,

            "message": message,

            # Useful for debugging
            "model_type": "TF-IDF + Logistic Regression"
        }

    except Exception as exc:
        app.logger.exception(
            "Prediction failed: %s", exc
        )

        return {
            "error": (
                "An error occurred while analyzing the job posting."
            )
        }


def _is_public_http_url(url):
    """Basic SSRF protection: allow only public HTTP(S) hosts and reject local IPs."""
    try:
        parsed = urlparse(url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            return False
        if parsed.username or parsed.password:
            return False
        host = parsed.hostname.rstrip(".").lower()
        if host in {"localhost", "localhost.localdomain"} or host.endswith(".local"):
            return False
        try:
            addresses = [ipaddress.ip_address(host)]
        except ValueError:
            addresses = [ipaddress.ip_address(item[4][0]) for item in
                         socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80),
                                            type=socket.SOCK_STREAM)]
        return bool(addresses) and all(addr.is_global for addr in addresses)
    except (ValueError, OSError, socket.gaierror):
        return False


_BOILERPLATE_ATTRS = re.compile(
    r"(?:cookie|consent|privacy[-_ ]?(?:notice|policy)|recommend|similar[-_ ]?(?:jobs?|search)|"
    r"related[-_ ]?(?:jobs?|content)|people[-_ ]?also[-_ ]?viewed|authentication|authwall|"
    r"sign[-_ ]?in|sign[-_ ]?up|login|signup|navigation|footer|site[-_ ]?header|"
    r"global[-_ ]?header|masthead|job[-_ ]?alert|sponsored|advertisement)",
    re.IGNORECASE,
)
_BOILERPLATE_HEADING = re.compile(
    r"^(?:people also viewed|similar jobs?|recommended jobs?|more jobs like this|"
    r"similar searches|you may also like|sign in|join now|create an account|"
    r"accept cookies?|cookie preferences?|privacy policy)$",
    re.IGNORECASE,
)
_JOB_CONTENT_MARKERS = re.compile(
    r"job description|responsibilit|qualifications?|requirements?|required skills|"
    r"what you(?:'|’)ll do|what you will do|benefits|experience|about the role|"
    r"summary|employment type|work location",
    re.IGNORECASE,
)
_AUTH_PROMPTS = re.compile(
    r"sign in to view|sign in to apply|log in to view|join (?:now|linkedin)|"
    r"create (?:a free )?account|continue with (?:google|apple|microsoft)|"
    r"already have an account|new to linkedin",
    re.IGNORECASE,
)


def _jsonld_job_postings(value):
    """Yield JobPosting objects from common JSON-LD graph/list shapes."""
    if isinstance(value, list):
        for item in value:
            yield from _jsonld_job_postings(item)
    elif isinstance(value, dict):
        kinds = value.get("@type", [])
        if isinstance(kinds, str):
            kinds = [kinds]
        if "JobPosting" in kinds:
            yield value
        for key, item in value.items():
            if key not in {"description", "articleBody"}:
                yield from _jsonld_job_postings(item)


def _schema_text(value):
    if isinstance(value, str):
        return BeautifulSoup(value, "html.parser").get_text(" ", strip=True)
    if isinstance(value, list):
        return "; ".join(filter(None, (_schema_text(item) for item in value)))
    if isinstance(value, dict):
        scalar = value.get("name") or value.get("value") or value.get("address")
        if scalar:
            return _schema_text(scalar)
        address_parts = [value.get(key) for key in (
            "streetAddress", "addressLocality", "addressRegion", "postalCode", "addressCountry"
        ) if value.get(key)]
        return ", ".join(_schema_text(item) for item in address_parts)
    return ""


def _jobposting_schema_text(posting):
    """Flatten useful schema.org JobPosting properties in a stable, readable order."""
    parts = []

    def add(label, value):
        text = re.sub(r"\s+", " ", _schema_text(value)).strip()
        if text:
            parts.append(f"{label}: {text}")

    add("Job title", posting.get("title"))
    add("Company", posting.get("hiringOrganization"))
    add("Location", posting.get("jobLocation") or posting.get("jobLocationType"))
    add("Employment type", posting.get("employmentType"))
    add("Job description", posting.get("description"))
    add("Responsibilities", posting.get("responsibilities"))
    add("Qualifications", posting.get("qualifications"))
    add("Skills", posting.get("skills"))
    add("Benefits", posting.get("jobBenefits"))
    return ". ".join(parts)


def _jobposting_matches_url(posting, page_url):
    canonical = posting.get("url") or posting.get("mainEntityOfPage")
    if isinstance(canonical, dict):
        canonical = canonical.get("@id") or canonical.get("url")
    if not isinstance(canonical, str):
        return False
    return canonical.rstrip("/") == page_url.rstrip("/")


def _remove_page_boilerplate(soup):
    for tag in soup(["script", "style", "noscript", "svg", "nav", "footer",
                     "aside", "form", "button", "iframe", "dialog"]):
        tag.decompose()
    for tag in soup.select(
        "[role='navigation'], [role='complementary'], [role='dialog'], "
        "[aria-hidden='true'], #cookie-banner, .cookie-banner, "
        "[class*='cookie-consent'], [id*='cookie-consent']"
    ):
        tag.decompose()

    for tag in list(soup.find_all(["a", "button", "p", "h2", "h3", "div", "section"])):
        text = re.sub(r"\s+", " ", tag.get_text(" ", strip=True))
        if len(text) <= 400 and _AUTH_PROMPTS.search(text):
            tag.decompose()

    for tag in list(soup.find_all(True)):
       attrs = getattr(tag, "attrs", None) or {}

    attributes = " ".join([
        str(attrs.get("id", "")),
        " ".join(attrs.get("class", []))
        if isinstance(attrs.get("class"), list)
        else str(attrs.get("class", "")),
        str(attrs.get("aria-label", "")),
        str(attrs.get("data-testid", "")),
    ])

    if _BOILERPLATE_ATTRS.search(attributes):
        tag.decompose()

    for heading in list(soup.find_all(["h1", "h2", "h3", "h4"])):
        heading_text = re.sub(r"\s+", " ", heading.get_text(" ", strip=True))
        if not _BOILERPLATE_HEADING.fullmatch(heading_text):
            continue
        section = heading.find_parent("section")
        if section:
            section.decompose()
        else:
            heading.decompose()


def _fallback_job_page_text(body):
    """Extract likely job content from HTML when JobPosting JSON-LD is absent."""
    soup = BeautifulSoup(body, "html.parser")
    auth_prompt_present = bool(_AUTH_PROMPTS.search(soup.get_text(" ", strip=True)))
    page_title = soup.title.get_text(" ", strip=True) if soup.title else ""
    metadata_root = soup.find("main") or soup.find("article") or soup.find(attrs={"role": "main"}) or soup
    h1 = metadata_root.find("h1") or soup.find("h1")
    job_title = h1.get_text(" ", strip=True) if h1 else ""

    company = ""
    company_node = metadata_root.select_one(
        '[itemprop="hiringOrganization"] [itemprop="name"], [itemprop="hiringOrganization"], [itemprop="name"]'
    )
    if company_node:
        company = company_node.get("content") or company_node.get_text(" ", strip=True)

    location_node = metadata_root.select_one(
        '[itemprop="jobLocation"], [class*="job-location"], [class*="jobLocation"]'
    )
    location = location_node.get("content") or location_node.get_text(" ", strip=True) if location_node else ""

    _remove_page_boilerplate(soup)
    candidates = []
    selectors = (
        '[itemprop="description"]', '[class*="job-description"]', '[id*="job-description"]',
        '[data-testid*="description"]', '[class*="description__text"]', '[class*="job-details"]',
    )
    for selector in selectors:
        for node in soup.select(selector):
            text = re.sub(r"\s+", " ", node.get_text(" ", strip=True)).strip()
            if len(text) >= 80:
                candidates.append((3, text))

    for node in soup.find_all(["main", "article"]):
        text = re.sub(r"\s+", " ", node.get_text(" ", strip=True)).strip()
        if len(text) >= 80:
            candidates.append((2, text))

    if not candidates:
        for node in soup.find_all(["section", "div"]):
            text = re.sub(r"\s+", " ", node.get_text(" ", strip=True)).strip()
            if 80 <= len(text) <= MAX_EXTRACTED_CHARS and _JOB_CONTENT_MARKERS.search(text):
                candidates.append((1, text))

    def candidate_score(candidate):
        priority, text = candidate
        marker_count = len(_JOB_CONTENT_MARKERS.findall(text))
        return priority * 100_000 + min(len(text), 20_000) + marker_count * 250

    content = max(candidates, key=candidate_score)[1] if candidates else ""
    if not content:
        text = re.sub(r"\s+", " ", (soup.body or soup).get_text(" ", strip=True)).strip()
        if auth_prompt_present or re.search(r"sign in|join now|log in|create an account|authentication required", text, re.I):
            raise ValueError("This page appears to require sign-in. Paste the job description instead.")
        if not _JOB_CONTENT_MARKERS.search(text):
            raise ValueError("Could not identify readable job-posting content. Paste the job description instead.")
        content = text
    if _AUTH_PROMPTS.search(content) and not _JOB_CONTENT_MARKERS.search(content):
        raise ValueError("This page appears to require sign-in. Paste the job description instead.")

    parts = []
    if job_title and len(job_title) < 240 and not re.search(r"sign in|join now|log in|create account", job_title, re.I):
        parts.append(f"Job title: {job_title}")
    if company and len(company) < 240:
        parts.append(f"Company: {company}")
    if location and len(location) < 500:
        parts.append(f"Location: {location}")
    if content:
        parts.append(content)
    if not parts and page_title and len(page_title) < 240:
        parts.append(page_title)
    return re.sub(r"\s+", " ", " ".join(parts)).strip()


def extract_job_text_from_url(url):
    """Fetch a public page and extract readable text; do not execute JavaScript."""
    current_url = url.strip()
    for _ in range(4):
        if not _is_public_http_url(current_url):
            raise ValueError("Please enter a valid public HTTP/HTTPS job-posting URL.")
        try:
            response = requests.get(
                current_url,
                headers={"User-Agent": USER_AGENT},
                timeout=REQUEST_TIMEOUT,
                allow_redirects=False,
                stream=True,
            )
        except requests.RequestException as exc:
            raise ValueError("Could not access this job page. You can paste the job description instead.") from exc

        if response.is_redirect or response.is_permanent_redirect:
            location = response.headers.get("Location")
            response.close()
            if not location:
                raise ValueError("The job page returned an invalid redirect.")
            current_url = urljoin(current_url, location)
            continue

        try:
            content_type = response.headers.get("Content-Type", "").lower()
            if response.status_code >= 400:
                raise ValueError("The job website did not allow access to this page. Paste the job description instead.")
            if "text/html" not in content_type and "text/plain" not in content_type:
                raise ValueError("This URL does not appear to be an HTML job page. Paste its job description instead.")
            chunks = []
            total = 0
            try:
                for chunk in response.iter_content(chunk_size=8192, decode_unicode=False):
                    if not chunk:
                        continue
                    total += len(chunk)
                    if total > 2 * 1024 * 1024:
                        raise ValueError("The job page is too large to analyze. Paste the job description instead.")
                    chunks.append(chunk)
            except requests.RequestException as exc:
                raise ValueError("The job page could not be downloaded completely. Paste the description instead.") from exc
            body = b"".join(chunks)
        finally:
            response.close()

        # Let BeautifulSoup honor the document's BOM/meta charset instead of
        # Requests' default ISO-8859-1 assumption for HTML without a charset.
        soup = BeautifulSoup(body, "html.parser")
        structured_postings = []
        for script in soup.find_all("script", type="application/ld+json"):
            try:
                structured_postings.extend(_jsonld_job_postings(json.loads(script.string or script.get_text())))
            except (json.JSONDecodeError, TypeError):
                continue
        structured_texts = [
            (int(_jobposting_matches_url(posting, current_url)), _jobposting_schema_text(posting))
            for posting in structured_postings
        ]
        structured_texts = [entry for entry in structured_texts if len(entry[1]) >= 80]
        if structured_texts:
            extracted = max(structured_texts, key=lambda entry: (entry[0], len(entry[1])))[1]
        else:
            extracted = _fallback_job_page_text(body)
        extracted = re.sub(r"\s+", " ", extracted).strip()
        if len(extracted) < 80:
            raise ValueError("Very little readable text was found. This site may require JavaScript or a login; paste the job description instead.")
        return extracted[:MAX_EXTRACTED_CHARS], current_url

    raise ValueError("The job page redirected too many times. Paste the job description instead.")


def extract_job_text_from_pdf(raw):
    """Extract selectable text from a bounded, text-based PDF upload."""
    with fitz.open(stream=raw, filetype="pdf") as pdf_doc:
        if pdf_doc.page_count > MAX_PDF_PAGES:
            raise ValueError(f"PDF has too many pages (maximum {MAX_PDF_PAGES}).")
        extracted_text = "\n".join(page.get_text("text") for page in pdf_doc)
    extracted_text = normalize_text(extracted_text)
    if not extracted_text:
        raise ValueError("No selectable text was found in this PDF.")
    return extracted_text[:MAX_EXTRACTED_CHARS]


@app.errorhandler(413)
def too_large_file(_error):
    return render_error("The uploaded file is too large (maximum 5 MB).",
                        "Upload a smaller PDF file and try again.")


@app.route("/", methods=["GET"])
def home():
    diagnostics_enabled = os.environ.get("SAFEHIRE_DIAGNOSTICS", "").lower() in {"1", "true", "yes"}
    return render_template("index.html", diagnostics_enabled=diagnostics_enabled)


def _diagnostics_are_available():
    enabled = os.environ.get("SAFEHIRE_DIAGNOSTICS", "").lower() in {"1", "true", "yes"}
    try:
        return enabled and ipaddress.ip_address(request.remote_addr or "").is_loopback
    except ValueError:
        return False


def _render_diagnostics(**context):
    response = make_response(render_template("diagnostics.html", **context))
    response.headers["Cache-Control"] = "no-store"
    return response


@app.route("/diagnostics", methods=["GET", "POST"])
def diagnostics():
    """Local-only, opt-in comparison. Submitted content is rendered back, never logged or stored."""
    if not _diagnostics_are_available():
        return "Diagnostics are disabled. Set SAFEHIRE_DIAGNOSTICS=1 and use localhost.", 404
    if request.method == "GET":
        return _render_diagnostics(reports=None)
    if not load_assets():
        return _render_diagnostics(reports=[], error="Model assets could not be loaded.")

    reports = []
    submitted_text = request.form.get("combined_text", "")
    if submitted_text.strip():
        reports.append(("Pasted text", submitted_text, None))

    uploaded = request.files.get("pdf_file")
    if uploaded and uploaded.filename:
        if not uploaded.filename.lower().endswith(".pdf"):
            reports.append(("PDF", "", "Only PDF files are supported."))
        else:
            try:
                raw_pdf = uploaded.read(5 * 1024 * 1024 + 1)
                if len(raw_pdf) > 5 * 1024 * 1024:
                    raise ValueError("PDF exceeds the 5 MB upload limit.")
                reports.append(("PDF", extract_job_text_from_pdf(raw_pdf), None))
            except Exception as exc:
                reports.append(("PDF", "", str(exc)))

    submitted_url = request.form.get("job_url", "").strip()
    if submitted_url:
        try:
            extracted_url, final_url = extract_job_text_from_url(submitted_url)
            reports.append((f"Job URL ({final_url})", extracted_url, None))
        except ValueError as exc:
            reports.append(("Job URL", "", str(exc)))

    if not reports:
        return _render_diagnostics(reports=[], error="Provide pasted text, a PDF, or a job URL.")
    
    detailed_reports = []

    for label, extracted, error in reports:
        report = {
            "label": label,
            "extracted": extracted,
            "error": error
        }

        if not error and extracted and extracted.strip():
            try:
                prediction = predict_job_text(
                    extracted,
                    source_label=label
                )

                if "error" in prediction:
                    report["error"] = prediction["error"]
                else:
                    report["score"] = prediction["model_output"]
                    report["probability"] = prediction["probability"]
                    report["prediction"] = prediction["prediction"]
                    report["result"] = prediction["result"]
                    report["threshold"] = prediction["threshold"]
                    report["model_type"] = prediction["model_type"]

            except Exception:
                app.logger.exception(
                    "Local diagnostics failed."
                )
                report["error"] = (
                    "Could not analyze this input."
                )

        elif not error:
            report["error"] = "No job posting text was extracted."

        detailed_reports.append(report)

    return _render_diagnostics(
        reports=detailed_reports,
        identical_inputs=False,
        report_count=len(detailed_reports)
    )

@app.route("/predict", methods=["GET", "POST"])
def predict():
    if request.method == "GET":
        return redirect(url_for("home"))

    input_type = request.form.get("input_type", "text")

    if input_type == "pdf":
        uploaded = request.files.get("pdf_file")

        if not uploaded or not uploaded.filename:
            return render_error(
                "Please choose a PDF file.",
                "No PDF was uploaded."
            )

        if not uploaded.filename.lower().endswith(".pdf"):
            return render_error(
                "Only PDF files are supported.",
                "Choose a file with a .pdf extension."
            )

        safe_name = secure_filename(uploaded.filename) or "uploaded.pdf"

        try:
            raw = uploaded.read(5 * 1024 * 1024 + 1)

            if len(raw) > 5 * 1024 * 1024:
                return render_error(
                    "The uploaded file is too large (maximum 5 MB).",
                    "Upload a smaller PDF file and try again."
                )

            extracted_text = extract_job_text_from_pdf(raw)

        except ValueError as exc:
            return render_error(
                str(exc),
                "Upload a shorter text-based job description PDF."
            )

        except Exception:
            app.logger.exception(
                "PDF extraction failed for %s",
                safe_name
            )

            return render_error(
                "Could not read this PDF.",
                "Make sure it is a valid, text-based PDF. "
                "Scanned PDFs need OCR, which is not enabled."
            )

        prediction = predict_job_text(
            extracted_text,
            source_label=f"PDF: {safe_name}"
        )

    elif input_type == "url":
        job_url = request.form.get("job_url", "").strip()

        if not job_url:
            return render_error(
                "Please enter a job-posting URL.",
                "No URL was provided."
            )

        try:
            extracted_text, final_url = extract_job_text_from_url(
                job_url
            )

        except ValueError as exc:
            return render_error(
                str(exc),
                "URL analysis could not be completed. "
                "You can use the text input instead."
            )

        prediction = predict_job_text(
            extracted_text,
            source_label="Job URL",
            source_url=final_url
        )

    else:
        combined_text = request.form.get("combined_text", "")

        if not combined_text.strip():
            return render_error(
                "Please enter the job description.",
                "No job description was provided."
            )

        prediction = predict_job_text(
            combined_text,
            source_label="Pasted text"
        )

    # Model prediction mein error aaya ho
    if "error" in prediction:
        return render_error(
            prediction["error"],
            "The posting could not be analyzed."
        )

    # Prediction ko existing SafeHire dashboard template mein bhejo
    return render_template(
        "index.html",
        prediction=prediction["prediction"],
        result=prediction["result"],
        probability=prediction["probability"],
        fraud_chance=prediction["fraud_chance"],
        model_output=prediction["model_output"],
        threshold=prediction["threshold"],
        score_available=prediction["score_available"],
        source_label=prediction["source_label"],
        source_url=prediction.get("source_url"),
        reason=prediction["message"],
        model_type=prediction["model_type"],
        diagnostics_enabled=_diagnostics_are_available()
    )


if __name__ == "__main__":
    app.run(debug=False)