# fastEntropy

## Setup

Requirements: [Rust](https://rustup.rs) and [uv](https://docs.astral.sh/uv/).

```sh
uv sync                  # creates .venv, installs dev deps, builds the Rust extension
uv run python main.py    # check it works
```

`uv run` rebuilds the Rust extension automatically when `.rs` files, `Cargo.toml` or `pyproject.toml` change.

## Tests

```sh
cargo test       # Rust
uv run pytest    # Python
```

## Profiler
samply
