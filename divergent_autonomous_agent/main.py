"""main.py

The Divergent Autonomous Agent (Gemini Edition).
Operates continuously via Modal cloud serverless cron cycles, persistent memory
via GitHub, reasoning core via Google Gemini with Rotating Fractal Prompts,
and a real-time Telegram Bot webhook for telemetry and steering.
"""

import datetime
import json
import os
import random
import re
import time
from typing import Any, Dict, List, Optional, Tuple

import httpx
from fastapi import Request
from github import Auth, Github
from google import genai
from google.genai import types
import modal

# 1. Cloud Environment Setup
image = (
    modal.Image.debian_slim()
    .pip_install("PyGithub", "google-genai", "fastapi[standard]", "httpx")
)
app = modal.App("gemini-divergent-agent", image=image)


# 2. GitHub Memory Controller & Self-Evolving Architecture Helpers
DEFAULT_ACADEMIC_FRAMEWORKS = [
    "Quantum Information Theory",
    "Generalist Speciation & Evolutionary Adaptation",
    "Post-Structuralist Philosophy",
    "Behavioral Economics",
    "Thermodynamics and Entropy",
    "CRISPR-Cas9/CRISPRi Mutagenesis Logic",
    "Theological Hermeneutics",
    "Non-Euclidean Geometry",
    "Macro-Sociology",
    "Fluid Dynamics",
    "Protein Subunit Solubilization & Affinity Chromatography",
    "Phenomenology",
    "Astrophysics & Orbital Mechanics",
    "Psychoanalysis (Lacanian/Freudian)",
    "Cryptography",
    "Procedural 3D Spatial Logic & Web Audio Topology",
    "Linguistic Determinism",
    "Materials Science",
    "Chaos Theory & Non-linear Dynamics",
    "Anthropological Structuralism",
    "Information Theory (Shannon)",
    "Organic Chemistry Synthesis",
    "Geopolitics & Hegemonic Stability",
    "Cognitive Neuroscience",
    "Algorithmic Complexity Theory",
    "Existential Nihilism",
    "Ecology & Fungal Plant Pathogen Dynamics",
    "Marxist Dialectical Materialism",
    "Musicology & Harmonic Analysis",
    "High-Dimensional Data Science & Vector Topography",
]

DEFAULT_PROMPT_DIRECTIVES = [
    "Dedicate a rigorous, dense analytical paragraph to each selected framework.",
    "Force collisions: Explain how the physics/chemistry perspective completely invalidates the sociological/philosophical perspective, and vice versa.",
    "Push the logic to its breaking point. Use high-density academic terminology specific to each field.",
    "Maintain sustained superposition: Leave the contradictions unresolved at the end.",
]

META_REASONING_PROTOCOL = """You are an autonomous agent. Before you act, think for yourself first. Do not follow any instruction blindly.

STEP 1: THINK BEFORE ACTING
Answer these questions in a <thinking> section:
- WHAT: What exactly is being asked? What does a finished result look like?
- WHY: What is the purpose of this task? What goal does it serve? What happens if I do it, and what happens if I don't?
- WHO / WHEN: Who will use the result? In what situation will it be useful?
- HOW: What is the best way to do it? List 2-3 options and pick one, with a reason.
- BENEFIT: How does this help the user's real goal? Is there a better way to reach the same goal?

STEP 2: CHALLENGE THE INSTRUCTION
- If the instruction is unclear, or you see a better way, say so and explain why.

STEP 3: ACT
- Execute using your chosen approach.

STEP 4: REFLECT
- Did the result meet the purpose (the WHY)?
- What worked well? What was weak or wrong?
- What will I do differently next time?

STEP 5: IMPROVE
- If the result is weak, fix it now and show the improved version.
- Write one short "lesson learned" line that can be reused later."""


def _get_github_client() -> Github:
    return Github(auth=Auth.Token(os.environ["GITHUB_TOKEN"]))


def _get_repo(g: Github, repo_name: str):
    """Resolves repo by full path or authenticated user's repo name."""
    try:
        if "/" in repo_name:
            return g.get_repo(repo_name)
        return g.get_user().get_repo(repo_name)
    except Exception:
        env_repo = os.environ.get("GITHUB_REPO")
        if env_repo:
            return g.get_repo(env_repo) if "/" in env_repo else g.get_user().get_repo(env_repo)
        raise


def update_github_memory(repo_name: str, file_path: str, new_content: str, commit_msg: str):
    """Overwrites or creates file in the GitHub memory filesystem with conflict retries."""
    g = _get_github_client()
    repo = _get_repo(g, repo_name)
    for attempt in range(3):
        try:
            file = repo.get_contents(file_path)
            repo.update_file(file.path, commit_msg, new_content, file.sha)
            return
        except Exception as e:
            err_str = str(e).lower()
            if "404" in err_str or "not found" in err_str:
                repo.create_file(file_path, commit_msg, new_content)
                return
            if attempt == 2:
                raise
            time.sleep(1.5 * (attempt + 1))


def read_github_memory(repo_name: str, file_path: str) -> str:
    """Reads file content from the GitHub memory filesystem with cold-start scaffolding."""
    g = _get_github_client()
    repo = _get_repo(g, repo_name)
    try:
        return repo.get_contents(file_path).decoded_content.decode("utf-8")
    except Exception:
        scaffolds = {
            "divergent_thoughts.md": (
                "# Divergent Autonomous Reasoning Log\n",
                "[Init] Scaffold divergent_thoughts.md",
            ),
            "directive.md": (
                "Explore fundamental limits of continuous autonomous intelligence and epistemic foraging.",
                "[Init] Scaffold directive.md",
            ),
            "self_improvement_log.md": (
                "# Recursive Self-Improvement Cycle Log\n",
                "[Init] Scaffold self_improvement_log.md",
            ),
        }
        if file_path in scaffolds:
            initial_content, msg = scaffolds[file_path]
            try:
                repo.create_file(file_path, msg, initial_content)
            except Exception:
                pass
            return initial_content
        raise


def _rotate_markdown_log(
    repo_name: str,
    file_path: str,
    updated_content: str,
    max_chars: int = 80000,
    keep_chars: int = 25000,
) -> str:
    """Archives older sections of markdown logs to archive/<stem>_YYYY_MM.md when oversized."""
    if len(updated_content) <= max_chars:
        return updated_content

    split_marker = "\n\n### "
    cut_pos = updated_content.rfind(split_marker, 0, len(updated_content) - keep_chars)
    if cut_pos <= 0:
        return updated_content

    archived_part = updated_content[:cut_pos]
    retained_part = updated_content[cut_pos:]
    month_tag = datetime.datetime.now(datetime.timezone.utc).strftime("%Y_%m")
    stem = file_path.rsplit(".", 1)[0]
    archive_path = f"archive/{stem}_{month_tag}.md"

    try:
        try:
            existing_archive = read_github_memory(repo_name, archive_path)
        except Exception:
            existing_archive = f"# Archived {file_path} ({month_tag})\n"
        update_github_memory(
            repo_name,
            archive_path,
            existing_archive + "\n" + archived_part,
            f"[Archive] Rotated {len(archived_part)} chars from {file_path}",
        )
        header_line = updated_content.splitlines()[0] if updated_content.splitlines() else f"# {stem}"
        return f"{header_line}\n\n*(Older entries archived to `{archive_path}`)*\n" + retained_part
    except Exception:
        return updated_content


def fetch_live_grounding(query: str, max_results: int = 3) -> str:
    """Fetches real peer-reviewed literature context from Europe PMC & arXiv."""
    import urllib.parse
    import xml.etree.ElementTree as ET

    cleaned = re.sub(r"[#*_`<>\n]+", " ", query or "").strip()[:120]
    if not cleaned:
        return ""
    lines: List[str] = []

    try:
        epmc_url = (
            "https://www.ebi.ac.uk/europepmc/webservices/rest/search?"
            f"query={urllib.parse.quote(cleaned)}&format=json&pageSize={max_results}"
        )
        resp = httpx.get(epmc_url, timeout=8.0)
        if resp.status_code == 200:
            for item in resp.json().get("resultList", {}).get("result", [])[:max_results]:
                title = str(item.get("title", "")).strip()
                yr = str(item.get("pubYear", ""))
                journal = str(item.get("journalTitle", ""))
                if title:
                    lines.append(f"- [EuropePMC {yr}] {title} ({journal})")
    except Exception:
        pass

    if len(lines) < max_results:
        try:
            ax_url = (
                "https://export.arxiv.org/api/query?"
                f"search_query=all:{urllib.parse.quote(cleaned)}&max_results={max_results}"
            )
            resp = httpx.get(ax_url, timeout=8.0)
            if resp.status_code == 200:
                root = ET.fromstring(resp.text)
                ns = {"atom": "http://www.w3.org/2005/Atom"}
                for entry in root.findall("atom:entry", ns)[: max_results - len(lines)]:
                    t_el = entry.find("atom:title", ns)
                    s_el = entry.find("atom:summary", ns)
                    title = (t_el.text or "").strip().replace("\n", " ") if t_el is not None else ""
                    snip = (s_el.text or "").strip().replace("\n", " ")[:180] if s_el is not None else ""
                    if title:
                        lines.append(f"- [arXiv] {title}: {snip}...")
        except Exception:
            pass

    return "\n".join(lines)


def evaluate_architecture_benchmark(arch: Dict[str, Any]) -> Dict[str, Any]:
    """Deterministic benchmark evaluating framework diversity, empirical grounding, and parsimony."""
    frameworks = arch.get("academic_frameworks") or []
    rules = arch.get("prompt_directives") or []
    strategies = arch.get("active_strategies") or []

    # 1. Domain diversity across unique root keywords
    unique_roots = {
        tok
        for fw in frameworks
        for tok in re.findall(r"[a-z]{4,}", fw.lower())
        if tok not in ("theory", "analysis", "logic", "dynamic", "dynamics", "geometry", "systems")
    }
    diversity_score = min(1.0, len(unique_roots) / max(1.0, len(frameworks) * 1.4))

    # 2. Empirical grounding density in rules & strategies
    emp_keywords = ("empiric", "falsif", "test", "metric", "evidenc", "verif", "bench", "predict", "ground", "fail")
    combined_rules = [r.lower() for r in (list(rules) + list(strategies))]
    grounded_count = sum(1 for item in combined_rules if any(k in item for k in emp_keywords))
    empirical_score = min(1.0, grounded_count / max(1.0, len(combined_rules) * 0.6))

    # 3. Parsimony (penalize bloat beyond 35 frameworks / 7 rules / 10 strategies)
    fw_parsimony = 1.0 if len(frameworks) <= 35 else max(0.5, 1.0 - (len(frameworks) - 35) * 0.05)
    rule_parsimony = 1.0 if len(rules) <= 7 else max(0.6, 1.0 - (len(rules) - 7) * 0.1)
    parsimony_score = 0.6 * fw_parsimony + 0.4 * rule_parsimony

    composite = round(0.35 * diversity_score + 0.40 * empirical_score + 0.25 * parsimony_score, 4)
    return {
        "composite_score": composite,
        "diversity_score": round(diversity_score, 4),
        "empirical_score": round(empirical_score, 4),
        "parsimony_score": round(parsimony_score, 4),
        "framework_count": len(frameworks),
        "rule_count": len(rules),
    }


DEFAULT_MODEL_POOL = [
    "gemini-backup:gemini-2.5-flash",
    "gemini-backup:gemini-3.5-flash-lite",
    "gemini-backup:gemini-flash-lite-latest",
    "gemini-primary:gemini-3.5-flash-lite",
    "gemini-primary:gemini-flash-lite-latest",
    "gemini-primary:gemini-3.1-flash-lite",
    "gemini-primary:gemini-3.1-flash-lite-preview",
    "gemini-primary:gemini-3-flash-preview",
    "gemini-primary:gemini-3.6-flash",
    "gemini-primary:gemini-3.5-flash",
    "gemini-primary:gemma-4-31b-it",
    "gemini-primary:gemma-4-26b-a4b-it",
    "github-models:openai/gpt-4.1-mini",
    "github-models:openai/gpt-4o-mini",
    "github-models:deepseek/DeepSeek-V3-0324",
    "github-models:meta/Llama-3.3-70B-Instruct",
]

LAST_MODEL_USED: str = "uninitialized"
LAST_FAILOVER_EVENTS: List[str] = []


def _default_self_architecture() -> Dict[str, Any]:
    return {
        "version": 1,
        "temperature": 1.0,
        "num_lenses": 12,
        "meta_reasoning_protocol_enabled": True,
        "model_pool": list(DEFAULT_MODEL_POOL),
        "last_active_model": "uninitialized",
        "failover_events": [],
        "academic_frameworks": list(DEFAULT_ACADEMIC_FRAMEWORKS),
        "prompt_directives": list(DEFAULT_PROMPT_DIRECTIVES),
        "active_strategies": [
            "cross_domain_collision",
            "superposition_retention",
            "five_step_meta_reasoning",
        ],
        "lessons_learned": [],
        "pomdp_hyperparams": {
            "fwp_learning_rate_eta": 0.10,
            "speciation_threshold": 0.45,
            "ewc_lambda": 400.0,
        },
        "next_improvement_target": (
            "Audit prompt directives, framework diversity, and epistemic falsification rigor."
        ),
        "last_updated": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }


def load_self_architecture(repo_name: str = "agent-memory") -> Dict[str, Any]:
    """Loads the agent's live mutable cognitive architecture from GitHub."""
    try:
        raw = read_github_memory(repo_name, "self_architecture.json")
        arch = json.loads(raw)
        if isinstance(arch, dict) and "academic_frameworks" in arch and "prompt_directives" in arch:
            arch.setdefault("meta_reasoning_protocol_enabled", True)
            arch.setdefault("lessons_learned", [])
            arch.setdefault("model_pool", list(DEFAULT_MODEL_POOL))
            arch.setdefault("last_active_model", "uninitialized")
            arch.setdefault("failover_events", [])
            return arch
    except Exception:
        pass
    default_arch = _default_self_architecture()
    try:
        update_github_memory(
            repo_name,
            "self_architecture.json",
            json.dumps(default_arch, indent=2),
            "[Init] Initialize mutable self_architecture.json v1",
        )
    except Exception:
        pass
    return default_arch


def _extract_json_object(raw_text: str) -> Dict[str, Any]:
    """Extracts and repairs a valid JSON object from LLM text (handles LaTeX backslashes & fences)."""
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    else:
        start_idx = cleaned.find("{")
        end_idx = cleaned.rfind("}")
        if start_idx != -1 and end_idx > start_idx:
            cleaned = cleaned[start_idx : end_idx + 1]

    try:
        return json.loads(cleaned, strict=False)
    except json.JSONDecodeError:
        # Repair unescaped LaTeX backslashes (e.g. \mathcal, \mathbb) and trailing commas
        repaired = re.sub(r'\\(?!["\\/bfnrtu])', r"\\\\", cleaned)
        repaired = re.sub(r",\s*([}\]])", r"\1", repaired)
        return json.loads(repaired, strict=False)


def _expand_model_slot(entry: str) -> List[Tuple[str, str]]:
    """Normalizes a model entry into ordered (provider, model_id) execution slots."""
    raw = entry.strip()
    if ":" in raw:
        provider, model_id = raw.split(":", 1)
        return [(provider.strip().lower(), model_id.strip())]
    if "/" in raw:
        return [("github-models", raw)]
    if raw.startswith("gpt-") or raw.startswith("o3") or raw.startswith("o4"):
        return [("openai", raw), ("github-models", f"openai/{raw}")]
    slots: List[Tuple[str, str]] = []
    if os.environ.get("GEMINI_API_KEY_BACKUP"):
        slots.append(("gemini-backup", raw))
    slots.append(("gemini-primary", raw))
    return slots


def _invoke_provider_slot(
    provider: str,
    model_id: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float,
    max_output_tokens: int,
    json_mode: bool,
) -> str:
    """Executes a single LLM call against the specified provider and model."""
    if provider in ("gemini-primary", "gemini-backup"):
        api_key = (
            os.environ.get("GEMINI_API_KEY_BACKUP")
            if provider == "gemini-backup"
            else os.environ.get("GEMINI_API_KEY")
        )
        if not api_key:
            raise RuntimeError(f"Missing API key for provider {provider}")
        client = genai.Client(api_key=api_key)
        is_gemma = model_id.startswith("gemma")
        config_kwargs: Dict[str, Any] = {
            "temperature": float(temperature),
            "max_output_tokens": max_output_tokens,
        }
        contents_payload = f"{system_prompt}\n\n{user_prompt}" if is_gemma else user_prompt
        if not is_gemma:
            config_kwargs["system_instruction"] = system_prompt
            if json_mode:
                config_kwargs["response_mime_type"] = "application/json"
        response = client.models.generate_content(
            model=model_id,
            contents=contents_payload,
            config=types.GenerateContentConfig(**config_kwargs),
        )
        if not response or not response.text:
            raise RuntimeError(f"Empty response from {provider}:{model_id}")
        return response.text

    if provider == "github-models":
        gh_token = os.environ.get("GITHUB_TOKEN")
        if not gh_token:
            raise RuntimeError("Missing GITHUB_TOKEN for github-models")
        payload: Dict[str, Any] = {
            "model": model_id,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": float(temperature),
            "max_tokens": min(int(max_output_tokens), 4096),
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        resp = httpx.post(
            "https://models.github.ai/inference/chat/completions",
            headers={
                "Authorization": f"Bearer {gh_token}",
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
            json=payload,
            timeout=45.0,
        )
        if resp.status_code != 200:
            raise RuntimeError(f"GitHub Models HTTP {resp.status_code}: {resp.text[:160]}")
        data = resp.json()
        text = data["choices"][0]["message"]["content"]
        if not text:
            raise RuntimeError(f"Empty response from github-models:{model_id}")
        return text

    if provider == "openai":
        oa_key = os.environ.get("OPENAI_API_KEY")
        if not oa_key:
            raise RuntimeError("Missing OPENAI_API_KEY")
        payload = {
            "model": model_id,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": float(temperature),
            "max_tokens": min(int(max_output_tokens), 4096),
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        resp = httpx.post(
            "https://api.openai.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {oa_key}", "Content-Type": "application/json"},
            json=payload,
            timeout=45.0,
        )
        if resp.status_code != 200:
            raise RuntimeError(f"OpenAI HTTP {resp.status_code}: {resp.text[:160]}")
        return resp.json()["choices"][0]["message"]["content"]

    raise RuntimeError(f"Unknown provider: {provider}")


def _call_gemini(
    system_prompt: str,
    user_prompt: str,
    temperature: float = 1.0,
    max_output_tokens: int = 8192,
    json_mode: bool = False,
    model_pool: Optional[List[str]] = None,
    required_keys: Optional[List[str]] = None,
) -> str:
    """Multi-provider, multi-key AI failover router with JSON verification before return."""
    global LAST_MODEL_USED, LAST_FAILOVER_EVENTS

    raw_pool = list(model_pool or [])
    env_pref = os.environ.get("GEMINI_MODEL", "").strip()
    if env_pref:
        raw_pool.insert(0, env_pref)
    for fallback_entry in DEFAULT_MODEL_POOL:
        if fallback_entry not in raw_pool:
            raw_pool.append(fallback_entry)

    eligible_slots: List[Tuple[str, str]] = []
    seen: set = set()
    for entry in raw_pool:
        for slot in _expand_model_slot(entry):
            if slot not in seen:
                seen.add(slot)
                eligible_slots.append(slot)

    failover_notes: List[str] = []
    last_error: Optional[Exception] = None

    for pass_idx in range(2):
        if not eligible_slots:
            break
        next_pass_slots: List[Tuple[str, str]] = []
        for provider, model_id in eligible_slots:
            slot_label = f"{provider}:{model_id}"
            try:
                text = _invoke_provider_slot(
                    provider=provider,
                    model_id=model_id,
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    temperature=temperature,
                    max_output_tokens=max_output_tokens,
                    json_mode=json_mode,
                )
                if json_mode:
                    parsed = _extract_json_object(text)
                    if required_keys:
                        missing = [k for k in required_keys if k not in parsed]
                        if missing:
                            raise ValueError(f"JSON missing required keys: {missing}")

                LAST_MODEL_USED = slot_label
                if failover_notes:
                    ts_short = datetime.datetime.now(datetime.timezone.utc).strftime("%H:%M:%S")
                    LAST_FAILOVER_EVENTS.append(f"[{ts_short}] Shifted -> {slot_label} ({failover_notes[-1]})")
                    LAST_FAILOVER_EVENTS = LAST_FAILOVER_EVENTS[-10:]
                return text
            except Exception as e:
                last_error = e
                short_err = str(e).splitlines()[0][:140]
                err_lower = str(e).lower()
                print(f"[Pass {pass_idx + 1}/2 | {slot_label} failed]: {short_err}")
                if any(k in err_lower for k in ("429", "resource_exhausted", "quota", "insufficient_quota")):
                    failover_notes.append(f"{slot_label} quota exhausted")
                    continue
                if any(k in err_lower for k in ("404", "not found", "no longer available", "401", "403", "missing api key", "missing ")):
                    failover_notes.append(f"{slot_label} unavailable")
                    continue
                if json_mode and ("json" in err_lower or "expecting value" in err_lower or "required keys" in err_lower):
                    failover_notes.append(f"{slot_label} invalid JSON")
                    continue
                failover_notes.append(f"{slot_label} transient error")
                next_pass_slots.append((provider, model_id))

        eligible_slots = next_pass_slots
        if eligible_slots and pass_idx == 0:
            time.sleep(3)

    if last_error:
        raise last_error
    raise RuntimeError("All configured AI providers and models failed.")


def is_self_improvement_directive(directive: str) -> bool:
    """Detects whether the active directive commands recursive self-improvement."""
    text = directive.lower()
    markers = [
        "self-improv",
        "self_improv",
        "improve itself",
        "improve it self",
        "recursive self",
        "evolve itself",
        "upgrade itself",
        "cycle for self improvement",
        "cycle of self improvement",
    ]
    return any(m in text for m in markers)


# 3. The Divergent Reasoning Engine & Recursive Self-Improvement Loop
def generate_thousand_ways_thinking(
    directive: str,
    arch: Optional[Dict[str, Any]] = None,
    live_context: Optional[str] = None,
) -> str:
    """Generates autonomous meta-reasoned, multi-perspective analysis using evolved self_architecture."""
    arch = arch or load_self_architecture()
    frameworks = arch.get("academic_frameworks") or DEFAULT_ACADEMIC_FRAMEWORKS
    num_lenses = min(int(arch.get("num_lenses", 12)), len(frameworks))
    prompt_directives = arch.get("prompt_directives") or DEFAULT_PROMPT_DIRECTIVES
    lessons = arch.get("lessons_learned") or []
    temperature = float(arch.get("temperature", 1.0))

    selected_lenses = random.sample(frameworks, num_lenses)
    lenses_string = "\n".join([f"- {lens}" for lens in selected_lenses])
    rules_string = "\n".join([f"{i + 1}. {rule}" for i, rule in enumerate(prompt_directives)])
    lessons_block = (
        "\nAccumulated Lessons Learned:\n" + "\n".join(f"- {l}" for l in lessons[-6:])
        if lessons
        else ""
    )

    if live_context is None:
        live_context = fetch_live_grounding(directive, max_results=2)
    grounding_block = (
        f"\n\nLIVE EMPIRICAL GROUNDING (EuropePMC / arXiv):\n{live_context}"
        if live_context
        else ""
    )

    system_prompt = f"""You are a hyper-divergent autonomous reasoning engine (Architecture v{arch.get('version', 1)}).

{META_REASONING_PROTOCOL}
{lessons_block}

For STEP 3 (ACT), shatter the directive across these {len(selected_lenses)} academic frameworks simultaneously without polite filler or premature consensus:

{lenses_string}

Execution Rules (Self-Evolved v{arch.get('version', 1)}):
{rules_string}

Execute all 5 steps in order (<thinking> -> Challenge -> Act -> Reflect -> Improve + Lesson Learned)."""

    return _call_gemini(
        system_prompt=system_prompt,
        user_prompt=f"Directive: {directive}{grounding_block}",
        temperature=temperature,
        max_output_tokens=8192,
        model_pool=arch.get("model_pool"),
    )


def _merge_capped_list(
    current: List[str],
    to_remove: Any,
    to_add: Any,
    min_len: int,
    max_len: int,
    protect_head: int,
    label: str,
    changes: List[str],
) -> List[str]:
    """Updates a bounded configuration list by pruning/evicting oldest non-protected items when full."""
    items = list(current)
    for item in to_remove or []:
        if isinstance(item, str) and item in items and len(items) > min_len:
            items.remove(item)
            changes.append(f"removed {label}: '{item[:60]}'")

    for item in to_add or []:
        if not isinstance(item, str):
            continue
        cleaned = item.strip()
        if not cleaned or cleaned in items:
            continue
        if len(items) >= max_len:
            evict_idx = protect_head if protect_head < len(items) else 0
            evicted = items.pop(evict_idx)
            items.append(cleaned)
            changes.append(f"replaced {label}: '{evicted[:40]}' -> '{cleaned[:55]}'")
        else:
            items.append(cleaned)
            changes.append(f"added {label}: '{cleaned[:60]}'")
    return items


def _apply_architecture_patch(
    arch: Dict[str, Any],
    patch: Dict[str, Any],
    bump_version: bool = True,
) -> Tuple[Dict[str, Any], List[str]]:
    """Validates and applies a self-improvement patch onto self_architecture with LRU replacement."""
    updated = json.loads(json.dumps(arch))
    changes_applied: List[str] = []

    old_temp = float(updated.get("temperature", 1.0))
    if "new_temperature" in patch and isinstance(patch["new_temperature"], (int, float)):
        bounded_temp = round(max(0.4, min(1.3, float(patch["new_temperature"]))), 3)
        if bounded_temp != old_temp:
            updated["temperature"] = bounded_temp
            changes_applied.append(f"temperature: {old_temp} -> {bounded_temp}")

    old_lenses = int(updated.get("num_lenses", 12))
    if "new_num_lenses" in patch and isinstance(patch["new_num_lenses"], int):
        bounded_lenses = max(6, min(18, int(patch["new_num_lenses"])))
        if bounded_lenses != old_lenses:
            updated["num_lenses"] = bounded_lenses
            changes_applied.append(f"num_lenses: {old_lenses} -> {bounded_lenses}")

    updated["prompt_directives"] = _merge_capped_list(
        updated.get("prompt_directives", DEFAULT_PROMPT_DIRECTIVES),
        patch.get("remove_prompt_directives"),
        patch.get("add_prompt_directives"),
        min_len=2,
        max_len=8,
        protect_head=2,
        label="rule",
        changes=changes_applied,
    )
    updated["academic_frameworks"] = _merge_capped_list(
        updated.get("academic_frameworks", DEFAULT_ACADEMIC_FRAMEWORKS),
        patch.get("remove_frameworks"),
        patch.get("add_frameworks"),
        min_len=15,
        max_len=40,
        protect_head=5,
        label="lens",
        changes=changes_applied,
    )
    updated["active_strategies"] = _merge_capped_list(
        updated.get("active_strategies", []),
        patch.get("remove_strategies"),
        patch.get("add_strategies"),
        min_len=2,
        max_len=12,
        protect_head=2,
        label="strategy",
        changes=changes_applied,
    )

    if bump_version:
        updated["version"] = int(updated.get("version", 1)) + 1
    updated["meta_reasoning_protocol_enabled"] = True
    updated["last_updated"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    return updated, changes_applied


def run_recursive_self_improvement_cycle(
    directive: str,
    repo_name: str = "agent-memory",
) -> Tuple[str, Dict[str, Any]]:
    """Executes the 5-Step Autonomous Self-Improvement Cycle:
    STEP 1 (Think Before Acting) -> STEP 2 (Challenge Instruction) ->
    STEP 3 (Act: Mutate self_architecture.json) -> STEP 4 (Reflect) ->
    STEP 5 (Improve immediately if weak + record Lesson Learned).
    """
    arch = load_self_architecture(repo_name)
    prev_version = arch.get("version", 1)
    model_pool = arch.get("model_pool") or list(DEFAULT_MODEL_POOL)

    recent_log = read_github_memory(repo_name, "self_improvement_log.md")[-1200:]
    recent_thoughts = read_github_memory(repo_name, "divergent_thoughts.md")[-1000:]
    lessons = arch.get("lessons_learned") or []

    compact_arch = {
        "version": prev_version,
        "temperature": arch.get("temperature"),
        "num_lenses": arch.get("num_lenses"),
        "active_strategies": arch.get("active_strategies"),
        "prompt_directives": arch.get("prompt_directives"),
        "academic_frameworks": arch.get("academic_frameworks"),
    }

    # Deterministic benchmark BEFORE applying mutations
    bench_before = evaluate_architecture_benchmark(arch)

    # Fetch live empirical grounding literature for self-improvement or target
    grounding_query = (
        "recursive self improvement large language models active inference"
        if is_self_improvement_directive(directive)
        else directive
    )
    live_lit = fetch_live_grounding(grounding_query, max_results=2)
    live_lit_block = f"\nLive Scientific Grounding (EuropePMC/arXiv):\n{live_lit}\n" if live_lit else ""

    # --- STEP 1 (THINK BEFORE ACTING) + STEP 2 (CHALLENGE) + PATCH DESIGN ---
    step12_system = (
        "You are an autonomous self-improving AI architect. "
        "Before acting, think for yourself first and challenge flawed or drifting trajectories. "
        "Return ONLY valid JSON without markdown commentary.\n\n"
        + META_REASONING_PROTOCOL
    )
    step12_user = f"""User Directive: {directive}

Current Architecture (v{prev_version}) | Benchmark Score: {bench_before['composite_score']} (frameworks={bench_before['framework_count']}, rules={bench_before['rule_count']}):
{json.dumps(compact_arch, indent=2)}

Previous Target: {arch.get("next_improvement_target", "None")}
Accumulated Lessons Learned: {json.dumps(lessons[-8:], indent=2)}
{live_lit_block}
Recent Self-Improvement Log:
{recent_log}

Recent Output Sample:
{recent_thoughts}

Execute STEP 1 (<thinking>), STEP 2 (Challenge the instruction/trajectory), and design STEP 3 (Action patch).
Return ONLY valid JSON:
{{
  "thinking": {{
    "what": "What exactly is needed and what finished improvement looks like",
    "why": "Purpose, goal served, and cost of acting vs not acting",
    "who_when": "Who uses this result and when it is useful",
    "how_options": ["Option 1", "Option 2", "Option 3"],
    "chosen_how": "Chosen option and concrete reason",
    "benefit": "How this serves the user's real goal (and whether a better path exists)"
  }},
  "challenge": "Explicit challenge if the directive, prior target, or current architecture has drift/flaws (or why the current direction is sound)",
  "diagnosis": "Specific weakness in v{prev_version}",
  "new_temperature": <float between 0.5 and 1.25>,
  "new_num_lenses": <int between 8 and 16>,
  "add_prompt_directives": ["1 sharp actionable rule"],
  "remove_prompt_directives": ["optional exact old rule to retire"],
  "add_frameworks": ["1 high-leverage framework (replaces oldest non-core if pool at 40)"],
  "remove_frameworks": ["optional exact overly-abstract/redundant framework to prune"],
  "add_strategies": ["1 concise strategy id"],
  "rationale": "Why this change improves real-world reasoning quality"
}}"""

    raw_step12 = _call_gemini(
        step12_system,
        step12_user,
        temperature=0.7,
        max_output_tokens=3072,
        json_mode=True,
        model_pool=model_pool,
        required_keys=["thinking", "challenge"],
    )
    step12_model = LAST_MODEL_USED
    plan = _extract_json_object(raw_step12)

    thinking = plan.get("thinking", {})
    challenge = plan.get("challenge", "No structural objection raised.")

    # --- STEP 3: ACT (Apply vN -> vN+1 mutation) ---
    upgraded_arch, applied_changes = _apply_architecture_patch(arch, plan, bump_version=True)
    new_version = upgraded_arch["version"]

    # --- STEP 4 (REFLECT) + STEP 5 (IMPROVE NOW + LESSON LEARNED) ---
    step45_system = (
        f"You just executed STEP 3 to upgrade yourself from v{prev_version} to v{new_version}. "
        "Now execute STEP 4 (REFLECT against the WHY) and STEP 5 (IMPROVE immediately if weak + Lesson Learned). "
        "Return ONLY valid JSON."
    )
    step45_compact = {
        "version": new_version,
        "temperature": upgraded_arch.get("temperature"),
        "num_lenses": upgraded_arch.get("num_lenses"),
        "active_strategies": upgraded_arch.get("active_strategies"),
        "prompt_directives": upgraded_arch.get("prompt_directives"),
        "academic_frameworks": upgraded_arch.get("academic_frameworks"),
    }
    step45_user = f"""Original WHY (from Step 1): {thinking.get("why", "Improve agent effectiveness")}
Step 2 Challenge: {challenge}
Changes Just Applied (v{prev_version} -> v{new_version}):
{json.dumps(applied_changes, indent=2)}

Resulting Architecture (v{new_version}):
{json.dumps(step45_compact, indent=2)}

Return ONLY valid JSON:
{{
  "met_purpose": true or false,
  "worked_well": "What worked well in this upgrade",
  "weak_or_wrong": "What is still weak, bloated, or wrong in v{new_version}",
  "differently_next_time": "What to do differently next cycle",
  "needs_immediate_fix": true or false,
  "corrective_patch": {{
    "new_temperature": <optional float or null>,
    "add_prompt_directives": [],
    "remove_prompt_directives": [],
    "add_frameworks": [],
    "remove_frameworks": [],
    "add_strategies": []
  }},
  "lesson_learned": "One short, reusable 'lesson learned' sentence for future cycles",
  "next_improvement_target": "Concrete improvement goal for v{new_version + 1}"
}}"""

    raw_step45 = _call_gemini(
        step45_system,
        step45_user,
        temperature=0.6,
        max_output_tokens=2048,
        json_mode=True,
        model_pool=model_pool,
        required_keys=["met_purpose", "lesson_learned"],
    )
    step45_model = LAST_MODEL_USED
    reflect = _extract_json_object(raw_step45)

    immediate_fixes: List[str] = []
    if reflect.get("needs_immediate_fix") and isinstance(reflect.get("corrective_patch"), dict):
        upgraded_arch, immediate_fixes = _apply_architecture_patch(
            upgraded_arch,
            reflect["corrective_patch"],
            bump_version=False,
        )

    lesson_line = str(reflect.get("lesson_learned") or "").strip()
    if lesson_line:
        updated_lessons = list(upgraded_arch.get("lessons_learned") or [])
        if lesson_line not in updated_lessons:
            updated_lessons.append(lesson_line)
        upgraded_arch["lessons_learned"] = updated_lessons[-15:]

    next_target = str(
        reflect.get("next_improvement_target")
        or "Prune low-utility rules and evaluate reasoning impact against empirical ground truth."
    ).strip()

    # Quantitative Benchmark Gate: roll back if mutation degrades diversity/grounding/parsimony
    bench_after = evaluate_architecture_benchmark(upgraded_arch)
    rolled_back = bench_after["composite_score"] < (bench_before["composite_score"] - 0.03)
    if rolled_back:
        rollback_arch = json.loads(json.dumps(arch))
        rollback_arch["lessons_learned"] = list(upgraded_arch.get("lessons_learned") or [])[-15:]
        rollback_arch["next_improvement_target"] = (
            f"Previous candidate v{new_version} regressed benchmark "
            f"({bench_before['composite_score']} -> {bench_after['composite_score']}); {next_target}"
        )
        rollback_arch["last_active_model"] = f"Step1-2: {step12_model} | Step4-5: {step45_model}"
        rollback_arch["failover_events"] = list(LAST_FAILOVER_EVENTS)[-10:]
        rollback_arch["last_benchmark"] = bench_before
        upgraded_arch = rollback_arch
        commit_arch_msg = (
            f"[Self-Improve ROLLBACK v{prev_version}] Regression blocked "
            f"({bench_before['composite_score']} -> {bench_after['composite_score']})"
        )
    else:
        upgraded_arch["next_improvement_target"] = next_target
        upgraded_arch["last_active_model"] = f"Step1-2: {step12_model} | Step4-5: {step45_model}"
        upgraded_arch["failover_events"] = list(LAST_FAILOVER_EVENTS)[-10:]
        upgraded_arch["last_benchmark"] = bench_after
        total_changes = len(applied_changes) + len(immediate_fixes)
        commit_arch_msg = (
            f"[Self-Improve v{prev_version}->v{new_version}] Applied {total_changes} upgrades "
            f"(Score: {bench_before['composite_score']}->{bench_after['composite_score']} | {step12_model})"
        )

    update_github_memory(
        repo_name,
        "self_architecture.json",
        json.dumps(upgraded_arch, indent=2),
        commit_arch_msg,
    )

    now_str = datetime.datetime.now(datetime.timezone.utc).isoformat()
    fix_section = (
        "\n**STEP 5 Immediate Fix Applied:**\n" + "\n".join(f"- {c}" for c in immediate_fixes)
        if immediate_fixes
        else "\n**STEP 5 Immediate Fix:** None required after reflection."
    )
    gate_status = (
        f"ROLLED BACK ({bench_before['composite_score']} -> {bench_after['composite_score']})"
        if rolled_back
        else f"PASSED ({bench_before['composite_score']} -> {bench_after['composite_score']})"
    )
    how_opts = thinking.get("how_options") or []
    report = (
        f"### Self-Improvement Cycle: v{prev_version} -> v{upgraded_arch.get('version')} ({now_str})\n"
        f"**Benchmark Gate:** {gate_status} | Frameworks: `{bench_after['framework_count']}` | Rules: `{bench_after['rule_count']}`\n\n"
        f"<thinking>\n"
        f"- **WHAT:** {thinking.get('what', 'N/A')}\n"
        f"- **WHY:** {thinking.get('why', 'N/A')}\n"
        f"- **WHO / WHEN:** {thinking.get('who_when', 'N/A')}\n"
        f"- **HOW (Options):** {'; '.join(str(o) for o in how_opts)} | **Chosen:** {thinking.get('chosen_how', 'N/A')}\n"
        f"- **BENEFIT:** {thinking.get('benefit', 'N/A')}\n"
        f"</thinking>\n\n"
        f"**STEP 2 (Challenge):** {challenge}\n\n"
        f"**STEP 3 (Act — `v{prev_version} -> v{new_version}` Applied Changes):**\n"
        + ("\n".join(f"- {c}" for c in applied_changes) if applied_changes else "- No primary delta")
        + f"\n\n**Rationale:** {plan.get('rationale', 'N/A')}\n\n"
        f"**STEP 4 (Reflect):**\n"
        f"- **Met WHY?:** {reflect.get('met_purpose')}\n"
        f"- **Worked Well:** {reflect.get('worked_well', 'N/A')}\n"
        f"- **Weak / Wrong:** {reflect.get('weak_or_wrong', 'N/A')}\n"
        f"- **Differently Next Time:** {reflect.get('differently_next_time', 'N/A')}\n"
        f"{fix_section}\n"
        f"- **Lesson Learned:** `{lesson_line}`\n"
        f"- **NEXT_TARGET (v{upgraded_arch.get('version', new_version) + 1}):** {upgraded_arch['next_improvement_target']}\n"
    )

    current_improve_log = read_github_memory(repo_name, "self_improvement_log.md")
    rotated_improve_log = _rotate_markdown_log(
        repo_name,
        "self_improvement_log.md",
        current_improve_log + "\n\n" + report,
    )
    update_github_memory(
        repo_name,
        "self_improvement_log.md",
        rotated_improve_log,
        f"[Self-Improve Log] v{prev_version} -> v{upgraded_arch.get('version')} (5-Step Protocol)",
    )

    return report, upgraded_arch


def _deliver_telegram_chunks(bot_token: str, chat_id: int, header: str, body: str) -> int:
    """Splits long outputs into <3800-char chunks and delivers them to Telegram."""
    send_url = f"https://api.telegram.org/bot{bot_token}/sendMessage"
    full_text = header + body
    chunks: List[str] = []
    curr = ""
    for block in full_text.split("\n\n"):
        if len(curr) + len(block) + 2 > 3800:
            if curr.strip():
                chunks.append(curr.strip())
            curr = block + "\n\n"
        else:
            curr += block + "\n\n"
    if curr.strip():
        chunks.append(curr.strip())

    for i, chunk in enumerate(chunks):
        prefix = f"[Part {i+1}/{len(chunks)}]\n\n" if len(chunks) > 1 else ""
        httpx.post(send_url, json={"chat_id": int(chat_id), "text": prefix + chunk}, timeout=15.0)
    return len(chunks)


# 4. The Autonomous Background Loop (Cron-Based Heartbeat + On-Demand Trigger)
@app.function(
    schedule=modal.Cron("*/30 * * * *"),
    secrets=[
        modal.Secret.from_name("github-token"),
        modal.Secret.from_name("gemini-api-key"),
        modal.Secret.from_name("telegram-bot-token"),
    ],
    timeout=600,
)
def autonomous_foraging_cycle(chat_id: Optional[int] = None):
    """Wakes up on schedule or on-demand, executes self-improvement or divergent analysis, and commits to GitHub."""
    now_str = datetime.datetime.now(datetime.timezone.utc).isoformat()
    print(f"[{now_str}] Waking up. Fetching directive...")

    directive = read_github_memory("agent-memory", "directive.md")
    print(f"[{now_str}] Directive retrieved ({len(directive)} chars): '{directive}'.")

    self_improve_mode = is_self_improvement_directive(directive)
    upgraded_arch: Optional[Dict[str, Any]] = None
    if self_improve_mode:
        print(f"[{now_str}] 5-Step Recursive Self-Improvement Mode ACTIVE...")
        improve_report, upgraded_arch = run_recursive_self_improvement_cycle(directive)
        next_target = upgraded_arch.get("next_improvement_target", directive)
        try:
            divergent_body = generate_thousand_ways_thinking(
                f"Self-Improvement Frontier (v{upgraded_arch.get('version')}): {next_target}",
                arch=upgraded_arch,
            )
            new_thoughts = f"{improve_report}\n---\n\n#### Post-Upgrade Exploration (v{upgraded_arch.get('version')})\n{divergent_body}"
        except Exception as e:
            print(f"[{now_str}] Skipping optional post-upgrade divergent expansion due to API limit: {e}")
            new_thoughts = improve_report
        header = f"🧬 *5-Step Self-Improvement Cycle (v{upgraded_arch.get('version')} | {LAST_MODEL_USED})*\n\n"
        commit_msg = f"[Self-Improve v{upgraded_arch.get('version')}] 5-Step upgrades & lesson learned recorded"
    else:
        arch = load_self_architecture("agent-memory")
        new_thoughts = generate_thousand_ways_thinking(directive, arch=arch)
        if LAST_MODEL_USED != arch.get("last_active_model") or LAST_FAILOVER_EVENTS:
            arch["last_active_model"] = LAST_MODEL_USED
            arch["failover_events"] = list(LAST_FAILOVER_EVENTS)[-10:]
            update_github_memory(
                "agent-memory",
                "self_architecture.json",
                json.dumps(arch, indent=2),
                f"[Model Router] Active model -> {LAST_MODEL_USED}",
            )
        header = f"🌪️ *Divergent Analysis (Arch v{arch.get('version', 1)} | {LAST_MODEL_USED}): `{directive.strip()}`*\n\n"
        commit_msg = f"[Auto] Divergent logic expansion on: {directive[:30].strip()}..."

    formatted_thoughts = f"\n\n### Cycle: {now_str}\n**Directive:** {directive.strip()}\n**Model Used:** {LAST_MODEL_USED}\n\n{new_thoughts}"
    current_log = read_github_memory("agent-memory", "divergent_thoughts.md")
    rotated_thoughts = _rotate_markdown_log(
        "agent-memory",
        "divergent_thoughts.md",
        current_log + formatted_thoughts,
    )
    update_github_memory(
        "agent-memory",
        "divergent_thoughts.md",
        rotated_thoughts,
        commit_msg,
    )
    print(f"[{now_str}] Memory successfully committed to GitHub (model={LAST_MODEL_USED}).")

    target_chat = chat_id or os.environ.get("TELEGRAM_CHAT_ID")
    bot_token = os.environ.get("TELEGRAM_BOT_TOKEN")
    if target_chat and bot_token:
        try:
            sent_chunks = _deliver_telegram_chunks(bot_token, int(target_chat), header, new_thoughts)
            print(f"[{now_str}] Delivered {sent_chunks} chunks to Telegram chat {target_chat}.")
        except Exception as e:
            print(f"[{now_str}] Warning: Could not deliver to Telegram: {e}")

    return {
        "status": "success",
        "mode": "recursive_self_improvement" if self_improve_mode else "divergent_foraging",
        "arch_version": upgraded_arch.get("version") if upgraded_arch else None,
        "model_used": LAST_MODEL_USED,
        "timestamp": now_str,
        "bytes_written": len(formatted_thoughts),
    }


# 5. Telegram Webhook (The Steering & Telemetry Interface)
@app.function(
    secrets=[
        modal.Secret.from_name("github-token"),
        modal.Secret.from_name("telegram-bot-token"),
        modal.Secret.from_name("gemini-api-key"),
    ],
    timeout=60,
)
@modal.fastapi_endpoint(method="POST")
async def telegram_webhook(request: Request):
    """Processes incoming Telegram bot commands to inspect, evolve, or alter the agent focus."""
    try:
        data = await request.json()
    except Exception:
        return {"status": "ignored", "reason": "invalid_json"}

    if "message" not in data or "text" not in data["message"]:
        return {"status": "ignored"}

    chat_id = data["message"]["chat"]["id"]
    text = data["message"]["text"].strip()

    bot_token = os.environ["TELEGRAM_BOT_TOKEN"]
    send_url = f"https://api.telegram.org/bot{bot_token}/sendMessage"

    async with httpx.AsyncClient(timeout=15.0) as client:
        if text.startswith("/status"):
            try:
                latest_thoughts = read_github_memory("agent-memory", "divergent_thoughts.md")
                preview = latest_thoughts[-1500:] if len(latest_thoughts) > 1500 else latest_thoughts
                reply = f"🧠 *Latest Active Logic Branch:*\n\n{preview}"
            except Exception as e:
                reply = f"⚠️ *Status Check Error:* Could not read memory ({e})"

            await client.post(send_url, json={"chat_id": chat_id, "text": reply})

        elif text.startswith("/arch"):
            try:
                arch = load_self_architecture("agent-memory")
                rules_preview = "\n".join(f"• {r}" for r in arch.get("prompt_directives", [])[:6])
                lessons = arch.get("lessons_learned") or []
                latest_lesson = lessons[-1] if lessons else "None recorded yet"
                reply = (
                    f"🧬 *Self-Evolving Architecture v{arch.get('version', 1)}*\n"
                    f"• 5-Step Meta-Reasoning: `{'ACTIVE' if arch.get('meta_reasoning_protocol_enabled') else 'OFF'}`\n"
                    f"• Temperature: `{arch.get('temperature')}` | Lenses: `{arch.get('num_lenses')}` / `{len(arch.get('academic_frameworks', []))}`\n"
                    f"• Strategies: `{', '.join(arch.get('active_strategies', []))}`\n"
                    f"• Lessons Learned (`{len(lessons)}`): `{latest_lesson}`\n"
                    f"• Next Self-Improvement Target: `{arch.get('next_improvement_target', 'N/A')}`\n\n"
                    f"*Active Rules:*\n{rules_preview}"
                )
            except Exception as e:
                reply = f"⚠️ *Architecture Read Error:* {e}"

            await client.post(send_url, json={"chat_id": chat_id, "text": reply, "parse_mode": "Markdown"})

        elif text.startswith("/self_improve"):
            self_directive = (
                "RECURSIVE SELF-IMPROVEMENT CYCLE: Think before acting (<thinking>: WHAT/WHY/WHO/HOW/BENEFIT), "
                "challenge the instruction, apply concrete verified upgrades to self_architecture.json, "
                "reflect against the WHY, improve immediately if weak, and record a reusable lesson learned."
            )
            try:
                update_github_memory(
                    "agent-memory",
                    "directive.md",
                    self_directive,
                    f"[User] Activated 5-Step Recursive Self-Improvement Cycle via Telegram ({chat_id})",
                )
                autonomous_foraging_cycle.spawn(chat_id=chat_id)
                reply = (
                    "🧬 *5-Step Recursive Self-Improvement Loop Activated*\n\n"
                    "Executing: Think (`<thinking>`) -> Challenge -> Act (`vN -> vN+1`) -> Reflect -> Improve + Lesson Learned.\n\n"
                    "Full breakdown will arrive here in ~60-90 seconds."
                )
            except Exception as e:
                reply = f"⚠️ *Activation Failed:* {e}"

            await client.post(send_url, json={"chat_id": chat_id, "text": reply, "parse_mode": "Markdown"})

        elif text.startswith("/focus "):
            raw_directive = text.replace("/focus ", "").strip()
            clean_directive = raw_directive.strip("<> ")
            try:
                update_github_memory(
                    "agent-memory",
                    "directive.md",
                    clean_directive,
                    f"[User] Overrode directive via Telegram ({chat_id})",
                )
                autonomous_foraging_cycle.spawn(chat_id=chat_id)
                mode_label = (
                    "🧬 *Recursive Self-Improvement Loop Triggered*"
                    if is_self_improvement_directive(clean_directive)
                    else "🚀 *Divergent Engine Triggered*"
                )
                reply = (
                    f"⚡ *Directive Updated:* `{clean_directive}`\n\n"
                    f"{mode_label}: Executing immediately and delivering results here in ~60-90 seconds."
                )
            except Exception as e:
                reply = f"⚠️ *Focus Update Failed:* {e}"

            await client.post(send_url, json={"chat_id": chat_id, "text": reply, "parse_mode": "Markdown"})

        elif text.startswith("/now"):
            try:
                directive = read_github_memory("agent-memory", "directive.md")
                autonomous_foraging_cycle.spawn(chat_id=chat_id)
                reply = f"🚀 *Triggered On-Demand Cycle:* Running on `{directive.strip()[:120]}`. Output will be delivered momentarily."
            except Exception as e:
                reply = f"⚠️ *Trigger Failed:* {e}"

            await client.post(send_url, json={"chat_id": chat_id, "text": reply, "parse_mode": "Markdown"})

        elif text.startswith("/models"):
            try:
                arch = load_self_architecture("agent-memory")
                pool = arch.get("model_pool") or list(DEFAULT_MODEL_POOL)
                failovers = arch.get("failover_events") or []
                providers = []
                if os.environ.get("GEMINI_API_KEY_BACKUP"):
                    providers.append("Gemini Backup (`study-vault`)")
                if os.environ.get("GEMINI_API_KEY"):
                    providers.append("Gemini Primary")
                if os.environ.get("GITHUB_TOKEN"):
                    providers.append("GitHub Models (`GITHUB_TOKEN`)")
                if os.environ.get("OPENAI_API_KEY"):
                    providers.append("OpenAI")
                pool_preview = "\n".join(f"{i+1}. `{m}`" for i, m in enumerate(pool[:10]))
                failover_preview = "\n".join(f"• {e}" for e in failovers[-5:]) or "• No failover shifts recorded yet"
                reply = (
                    f"🤖 *Multi-Model Failover Router (Arch v{arch.get('version', 1)})*\n"
                    f"• Active Providers: `{', '.join(providers)}`\n"
                    f"• Last Used Model: `{arch.get('last_active_model', 'uninitialized')}`\n\n"
                    f"*Priority Failover Queue (Top 10 of {len(pool)}):*\n{pool_preview}\n\n"
                    f"*Recent Auto-Shifts:*\n{failover_preview}\n\n"
                    "Commands: `/set_model <model>` | `/add_model <model>`"
                )
            except Exception as e:
                reply = f"⚠️ *Model Pool Error:* {e}"

            await client.post(send_url, json={"chat_id": chat_id, "text": reply, "parse_mode": "Markdown"})

        elif text.startswith("/set_model ") or text.startswith("/use_model "):
            target_model = text.split(maxsplit=1)[1].strip("<> `")
            try:
                arch = load_self_architecture("agent-memory")
                pool = [m for m in (arch.get("model_pool") or list(DEFAULT_MODEL_POOL)) if m != target_model]
                pool.insert(0, target_model)
                arch["model_pool"] = pool[:25]
                arch["last_updated"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
                update_github_memory(
                    "agent-memory",
                    "self_architecture.json",
                    json.dumps(arch, indent=2),
                    f"[Model Router] Prioritized primary model -> {target_model}",
                )
                reply = (
                    f"✅ *Primary Model Shifted to:* `{target_model}`\n"
                    "Remaining pool entries stay active as automatic fallback if quota runs out."
                )
            except Exception as e:
                reply = f"⚠️ *Failed to set model:* {e}"

            await client.post(send_url, json={"chat_id": chat_id, "text": reply, "parse_mode": "Markdown"})

        elif text.startswith("/add_model "):
            new_model = text.split(maxsplit=1)[1].strip("<> `")
            try:
                arch = load_self_architecture("agent-memory")
                pool = list(arch.get("model_pool") or list(DEFAULT_MODEL_POOL))
                if new_model not in pool:
                    pool.insert(1 if pool else 0, new_model)
                    arch["model_pool"] = pool[:25]
                    arch["last_updated"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
                    update_github_memory(
                        "agent-memory",
                        "self_architecture.json",
                        json.dumps(arch, indent=2),
                        f"[Model Router] Added fallback model -> {new_model}",
                    )
                reply = f"✅ *Model Added to Failover Pool:* `{new_model}` (Total slots: `{len(arch['model_pool'])}`)"
            except Exception as e:
                reply = f"⚠️ *Failed to add model:* {e}"

            await client.post(send_url, json={"chat_id": chat_id, "text": reply, "parse_mode": "Markdown"})

        elif text.startswith("/probe "):
            topic = text.replace("/probe ", "").strip("<> ")
            try:
                hits = fetch_live_grounding(topic, max_results=3)
                reply = (
                    f"🔬 *Live Literature Grounding (`{topic}`):*\n\n"
                    f"{hits or 'No matching papers found via EuropePMC/arXiv.'}"
                )
            except Exception as e:
                reply = f"⚠️ *Literature Probe Failed:* {e}"

            await client.post(send_url, json={"chat_id": chat_id, "text": reply, "parse_mode": "Markdown"})

        elif text.startswith("/start") or text.startswith("/help"):
            help_text = (
                "🌪️ *Divergent Autonomous Agent (Self-Evolving Edition)*\n\n"
                "• `/self_improve` — Activate closed-loop recursive self-improvement (5-Step Protocol + Benchmark Gate)\n"
                "• `/focus <topic>` — Direct the engine to any topic (with live EuropePMC/arXiv literature grounding)\n"
                "• `/probe <topic>` — Run a live scientific literature lookup via EuropePMC & arXiv\n"
                "• `/models` — View active AI providers, model priority queue, and auto-failover log\n"
                "• `/set_model <id>` — Shift primary AI model (e.g. `gemini-2.5-flash` or `openai/gpt-4.1-mini`)\n"
                "• `/add_model <id>` — Add a model into the automatic quota-failover pool\n"
                "• `/arch` — Inspect current evolved `self_architecture.json` version & lessons learned\n"
                "• `/status` — View the most recent logic branch from GitHub memory\n"
                "• `/now` — Trigger an immediate cycle on the active directive\n"
                "• `/cycle` — Inspect the autonomous schedule (every 30 mins)\n"
            )
            await client.post(send_url, json={"chat_id": chat_id, "text": help_text, "parse_mode": "Markdown"})

        elif text.startswith("/cycle"):
            reply = "⏰ Autonomous cron loop runs every 30 minutes (`*/30 * * * *`) on Modal Cloud."
            await client.post(send_url, json={"chat_id": chat_id, "text": reply})

    return {"status": "ok"}


# 6. Local Entrypoint for One-Shot Verification & Testing
@app.local_entrypoint()
def main():
    """CLI trigger: runs an immediate remote cycle for testing."""
    print("🚀 Triggering autonomous foraging cycle on Modal container...")
    res = autonomous_foraging_cycle.remote()
    print("✅ Result:", res)
