# RF-DETR+ - Agent Instructions

This file provides detailed technical context for AI coding agents working with RF-DETR+.

**Canonical Sources:**

- **Contribution Guidelines:** [.github/CONTRIBUTING.md](.github/CONTRIBUTING.md) - The authoritative source for all contribution practices
- **Human Documentation:** [README.md](README.md) - Project overview and usage
- **Copilot Instructions:** [.github/copilot-instructions.md](.github/copilot-instructions.md) - GitHub Copilot-specific guidance

This document supplements the contribution guidelines with detailed technical information for automated tooling.

## Agent Responsibilities

As an AI agent contributing to RF-DETR+, you are responsible for:

1. **Following test-driven development practices**

    - Write failing tests first for bug fixes
    - Write comprehensive tests for new features
    - Ensure final PR commit has all tests passing

2. **Adhering to code quality standards**

    - Run `pre-commit run --all-files` before every commit
    - Follow type hint and docstring requirements
    - Use direct imports (not `import ... as` pattern)

3. **Maintaining agentic documentation**

    - Update `AGENTS.md` when architecture patterns or technical conventions change
    - Update `.github/copilot-instructions.md` when high-level guidance changes
    - Update `.github/CONTRIBUTING.md` when human workflow is affected
    - Apply updates after receiving major feedback in PR reviews

4. **Consulting maintainers before major changes**

    - Open an issue before adding new models or significant features
    - Wait for approval on approach before implementing

5. **Writing secure, minimal code**

    - Avoid over-engineering and unnecessary abstractions
    - Write secure code (prevent injection vulnerabilities)
    - Follow existing patterns in the codebase

> [!NOTE]
>
> Keeping documentation current ensures consistency across agent contributions and reduces repeated feedback on the same issues.

## Build & Development Environment

> [!NOTE]
>
> **Canonical Reference:** See [Development Environment Setup](.github/CONTRIBUTING.md#development-environment-setup) in CONTRIBUTING.md for complete setup instructions.

### Setup

```bash
# Install uv (if not already installed)
pip install uv

# Full development environment (always use this; the `onnx` extra carries the ONNX tooling the export tests need)
uv sync --all-groups --all-extras
```

**Prerequisites:** Python >=3.10 (tested on 3.10-3.13)

### Dependency Information

See `pyproject.toml` for complete dependency specifications:

- **Core:** `rfdetr>=1.12.0,<2` (Base RF-DETR package with all core dependencies; 1.12.0 adds the backbone registry the PE-Core-T models need) and `timm>=1.0.27,<2` (PE-Core-T trunk).
- **Development:** `tests`, `build`, `dev` groups, and `pin-onnx` (the ONNX Runtime release the quantization CI scores with; change the version there, not in a workflow)

**Important:** RF-DETR+ is an extension package that depends on the base `rfdetr` package. All core model architecture, training logic, and utilities come from `rfdetr`.

## Testing

> [!NOTE]
>
> **Canonical Reference:** See [Test-Driven Development](.github/CONTRIBUTING.md#test-driven-development) in CONTRIBUTING.md for complete guidelines.
>
> **CI Workflows (Source of Truth):** See `.github/workflows/` for exact test commands used in CI.

### Commands

```bash
# CPU tests (default for local development) - matches CI
uv run --no-sync pytest src/ tests/ -m "not gpu and not quantization" --cov=rfdetr_plus --cov-report=xml

# GPU tests (requires GPU)
uv run --no-sync pytest src/ tests/ -m gpu

# Quantization accuracy-drop tests (download COCO val2017 and weights, over ten minutes on CPU)
uv run --no-sync pytest tests/ -m quantization -s

# Pre-commit checks (ALWAYS run before committing)
pre-commit run --all-files
```

### Testing Principles

> [!IMPORTANT]
>
> **Testing Requirements:**
>
> - ⚠️ **During development:** Tests may fail as you work through TDD cycle
> - ✅ **Before opening PR:** Final commit MUST have all tests passing
> - ✅ **Before each commit:** Run `pre-commit run --all-files`

**Test-Driven Development:**

1. **Bug fixes:** Write failing test → Fix code → Verify all tests pass
2. **New features:** Write comprehensive tests → Implement feature → Refactor

**Test Organization:**

- Mirror the package in `tests/`: a test for `src/rfdetr_plus/<pkg>/` lives in `tests/<pkg>/` (for example `tests/models/`, `tests/assets/`). Each test folder is a package (`__init__.py`), and fixtures shared by several modules go in the nearest common `conftest.py`.
- Use absolute imports in tests, including imports from other test modules and helpers (for example, `from tests.models.helpers import ...`).
- Patch with the `mocker` fixture (`pytest-mock`, in the `tests` group) in preference to `with patch(...)` blocks and `@patch` stacks. Keep a `with` block only where a patch must end before the end of the test. Use `monkeypatch` for environment variables, `sys.modules` and attributes.
- Group related tests in classes
- Keep test names short: drop filler words such as `a`, `an`, `the`, `that`, `when` and `is`
- Use `pytest.param(..., id="name")` only for a function, object, compound setup passed as one case, a per-case mark, or when the raw value would produce an unclear/empty ID (e.g., `""`); use bare string/number/boolean/`None` values otherwise, and do not maintain a parallel `ids` list
- Mark GPU/heavy tests with `@pytest.mark.gpu`
- Never use `pytest.importorskip`, and do not use `pytest.skip()` for missing optional dependencies (a pre-commit hook enforces this). Gate such tests with a named `pytest.mark.skipif` decorator applied to the test, the class, or a `pytest.param(..., marks=...)` case, never through a module-level `pytestmark`: a gate there is easy to overlook when a test is added later. Name every skip marker `_requires_<what the test needs>` (`_requires_cuda`, `_requires_no_cuda` for a test that needs it absent), private by its leading underscore, and never write an inline `pytest.mark.skipif(...)` condition on a test, class or case, device and platform gates included; a gate two or more modules use lives in `tests/_markers.py`. Import the optional package locally inside the test or helper. Reserve in-body `pytest.skip()` for conditions that can only be discovered at runtime
- Avoid multiple validation cases in a single test - see [CONTRIBUTING.md](.github/CONTRIBUTING.md#avoid-multiple-validation-cases-in-a-single-test) for details
- Fixtures return ready-to-use concrete state or a cohesive tuple of related state. Do not return a callable factory unless fixture-managed lifecycle is required; use an ordinary helper function for configurable construction.
- Keep fixture dependencies minimal, unpack only the values a test needs, and avoid aliases or wrappers that merely rename or forward an object without adding meaning.

**CI Information:** See [CI Testing](.github/CONTRIBUTING.md#ci-testing) in CONTRIBUTING.md for details on OS/Python version matrix and workflow configurations.

## Code Quality & Linting

> [!NOTE]
>
> **Canonical Reference:** See [Code Quality and Linting](.github/CONTRIBUTING.md#code-quality-and-linting) in CONTRIBUTING.md for setup and details.

### Command

```bash
# Always run full pre-commit (not individual tools)
pre-commit run --all-files
```

> [!TIP]
>
> Pre-commit hooks will auto-format many issues. Review changes and re-stage files.

**Configuration Files:**

- `.pre-commit-config.yaml` - Pre-commit hooks (ruff, mdformat, prettier, codespell)
- `pyproject.toml` - Ruff linting rules (`[tool.ruff]` section)

**License Header (required for all Python files):**

```python
# ------------------------------------------------------------------------
# RF-DETR+
# Copyright (c) 2026 Roboflow, Inc. All Rights Reserved.
# Licensed under the Platform Model License 1.0 [see LICENSE for details]
# ------------------------------------------------------------------------
```

## Package Building

```bash
# Install build dependencies
uv sync --group build

# Build distributions
uv build

# Validate build
uv run twine check --strict dist/*
```

**Build outputs:**

- Source distribution: `dist/rfdetr_plus-*.tar.gz`
- Wheel: `dist/rfdetr_plus-*.whl`

## Project Structure

> [!NOTE]
>
> **Canonical Reference:** See [Project Structure](.github/CONTRIBUTING.md#project-structure) in CONTRIBUTING.md for complete project organization, directory descriptions, and configuration files.
>
> **Quick summary:** `src/rfdetr_plus/` (source code - XLarge/2XLarge DINOv2 variants and Atto/Femto/Pico PE-Core-T variants), `tests/` (test suite), `.github/` (CI/CD), `pyproject.toml` (dependencies and config).
>
> RF-DETR+ is an extension package. Internal organization is simpler than the base `rfdetr` package.

## Architecture & Conventions

> [!NOTE]
>
> **Canonical Reference:** See [Architecture & Conventions](.github/CONTRIBUTING.md#architecture--conventions) in CONTRIBUTING.md for complete architecture patterns, import conventions, logging guidelines, and security best practices.

**Quick summary:**

- RF-DETR+ extends `rfdetr` package with XLarge and 2XLarge (DINOv2) and Atto, Femto and Pico (PE-Core-T) variants
- The PE-Core-T encoder lives in `src/rfdetr_plus/models/pe_core.py` and is plugged into `rfdetr` through `rfdetr.models.backbone.register_backbone` (encoder name `pe_core_t`); importing `rfdetr_plus.models` registers it
- Always use direct imports (not `import ... as`)
- Use `logger.debug()` for detailed info, `logger.info()` for high-level status
- Follow security best practices (avoid injection vulnerabilities)

## Common Workflows

### Making Changes

1. **Setup:** `uv sync --all-groups --all-extras`
2. **Before changes:** Run tests to establish baseline
3. **Development:**
    - Make minimal, focused changes
    - Follow existing patterns and conventions (see [Architecture & Conventions](.github/CONTRIBUTING.md#architecture--conventions))
    - Add type hints and docstrings
4. **Testing:**
    - Bug fixes: Write test first, then fix
    - Features: Test all major use cases
    - Run: `uv run --no-sync pytest src/ tests/ -m "not gpu and not quantization"`
5. **Quality checks:** `pre-commit run --all-files`
6. **Build (if needed):** `uv build`
7. **Commit:** Pre-commit hooks run automatically

## CI/CD Workflows

GitHub Actions workflows in `.github/workflows/`:

- **Tests:** CPU and GPU test workflows across OS/Python versions
- **Quantization:** `ci-tests-quantization.yml` runs the `quantization`-marked accuracy-drop tests on one CPU runner
- **Build:** Package building and validation
- **Publishing:** Release automation

**Concurrency:** PRs cancel in-progress runs on new pushes

## Additional Resources

- **RF-DETR+ Repository:** https://github.com/roboflow/rf-detr_plus
- **Base RF-DETR Repository:** https://github.com/roboflow/rf-detr
- **Base RF-DETR Documentation:** https://rfdetr.roboflow.com
- **Issues:** https://github.com/roboflow/rf-detr_plus/issues
- **Discord:** https://discord.gg/GbfgXGJ8Bk
- **Contributing:** [.github/CONTRIBUTING.md](.github/CONTRIBUTING.md)
- **Copilot Instructions:** [.github/copilot-instructions.md](.github/copilot-instructions.md)

---

**Note:** This file is designed for AI coding agents. For human-readable project information, see README.md. For contribution guidelines, see .github/CONTRIBUTING.md.
