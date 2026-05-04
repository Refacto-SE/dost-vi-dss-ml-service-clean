"""CLI entrypoint for synthetic data augmentation."""

import logging
import logging.config
import tomllib
from pathlib import Path

import typer

from .config import SynthesisConfig
from .synthesizer import DataSynthesizer

logger = logging.getLogger(__name__)


def run(
    num_degraded: int | None = typer.Option(
        None,
        "--num-degraded",
        min=0,
        help="Override number of rule-based degraded rows",
    ),
    num_llm: int | None = typer.Option(
        None,
        "--num-llm",
        min=0,
        help="Override number of LLM-generated rows",
    ),
    num_template: int | None = typer.Option(
        None,
        "--num-template",
        min=0,
        help="Override number of template-stamped rows",
    ),
    skip_llm: bool = typer.Option(
        False,
        "--skip-llm",
        help="Skip Ollama LLM generation and only use rule-based degraded rows",
    ),
    skip_template: bool = typer.Option(
        False,
        "--skip-template",
        help="Skip deterministic template generation",
    ),
    output: str | None = typer.Option(
        None,
        "--output",
        help="Override output CSV path",
    ),
) -> None:
    """Generate synthetic low/medium viability rows and save augmented CSV."""
    _configure_logging()

    config = SynthesisConfig()
    output_path = Path(output) if output else None

    synthesizer = DataSynthesizer(config=config)

    try:
        result_df = synthesizer.synthesize(
            num_degraded_rows=num_degraded,
            num_llm_rows=num_llm,
            num_template_rows=num_template,
            skip_llm=skip_llm,
            skip_template=skip_template,
            output_csv=output_path,
        )
        logger.info(f"Synthesis complete: {len(result_df)} rows written")
    except Exception as exc:
        logger.error(f"Data synthesis failed: {exc}", exc_info=True)
        raise typer.Exit(code=1)


def _configure_logging() -> None:
    config_path = Path(__file__).with_name("logging.toml")
    if config_path.is_file():
        with config_path.open("rb") as f:
            logging.config.dictConfig(tomllib.load(f))
    else:
        logging.basicConfig(level=logging.INFO)


def main() -> None:
    """Entry point for the poetry console script."""
    typer.run(run)


if __name__ == "__main__":
    main()
