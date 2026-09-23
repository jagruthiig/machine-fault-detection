# Contributing to Machine Fault Detection

Thank you for your interest in contributing! This is an educational project and all improvements are welcome.

## How to Contribute

### Reporting Bugs
1. Search [existing issues](../../issues) first.
2. Open a new issue with:
   - A clear title
   - Steps to reproduce
   - Expected vs actual behaviour
   - Python version and OS

### Suggesting Features
Open an issue tagged `enhancement` describing:
- What problem it solves
- How it fits the educational goal of the project

### Submitting a Pull Request
1. Fork the repository
2. Create a branch: `git checkout -b feature/your-feature-name`
3. Make your changes
4. Run the tests: `pytest tests/ -v` — all 57 must pass
5. Commit with a clear message: `git commit -m "Add: short description"`
6. Push and open a Pull Request against `main`

## Code Style
- Follow existing code style (PEP 8)
- Add docstrings to all public functions
- Include educational comments explaining *why*, not just *what*
- New features should include unit tests in `tests/`

## Educational Principle
This project prioritises **explainability over accuracy**. Any contribution should:
- Keep code readable for beginners
- Prefer simple, documented approaches over opaque optimisations
- Add explanatory comments or notebook cells when introducing new concepts

## Questions?
Open a [Discussion](../../discussions) — no question is too basic.
