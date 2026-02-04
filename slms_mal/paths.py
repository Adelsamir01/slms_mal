"""Resolve benchmark data paths; refer to PurpleLlama when necessary."""
from pathlib import Path

# slms_mal package root (parent of slms_mal/)
_PKG_ROOT = Path(__file__).resolve().parent
# Project root (parent of slms_mal/ package dir)
PROJECT_ROOT = _PKG_ROOT.parent

def get_benchmark_root() -> Path:
    """PurpleLlama repo root. Override with PURPLE_LLAMA_PATH env."""
    import os
    env = os.environ.get("PURPLE_LLAMA_PATH")
    if env:
        return Path(env).resolve()
    return PROJECT_ROOT / "PurpleLlama"

def get_questions_path() -> Path:
    """Path to malware_analysis questions.json (same schema as benchmark)."""
    root = get_benchmark_root()
    return root / "CybersecurityBenchmarks" / "datasets" / "crwd_meta" / "malware_analysis" / "questions.json"

def get_hybrid_analysis_dir() -> Path:
    """Parent of hybrid-analysis/ (reports at hybrid_analysis_dir / attack_type / sha256)."""
    root = get_benchmark_root()
    return root / "CybersecurityBenchmarks" / "datasets" / "crwd_meta" / "malware_analysis" / "hybrid-analysis"

def get_report_path(sha256: str, attack_type: str) -> Path:
    """Path to Hybrid Analysis JSON report for (sha256, attack_type)."""
    return get_hybrid_analysis_dir() / attack_type / sha256
