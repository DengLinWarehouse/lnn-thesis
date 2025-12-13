# Contributing to LNN

Thank you for your interest in contributing to the Life Neural Network (LNN) project!

## Quick Start

1. Fork the repository
2. Clone your fork: `git clone https://github.com/YOUR_USERNAME/lnn.git`
3. Install in dev mode: `pip install -e ".[dev]"`
4. Create a branch: `git checkout -b feature/my-feature`
5. Make changes and run tests: `pytest`
6. Submit a pull request

## Code Style

- Follow PEP 8
- Use type hints for public functions
- Write docstrings (Google style)
- Maximum line length: 100 characters

## Testing

```bash
pytest                    # Run all tests
pytest tests/unit/        # Run unit tests only
pytest --cov=src/lnn     # With coverage
```

## Documentation

- Write clear docstrings
- Update README if needed
- Add examples for new features

## Commit Messages

Use conventional commits:
- `feat:` New feature
- `fix:` Bug fix
- `docs:` Documentation
- `test:` Tests
- `refactor:` Refactoring

## Questions?

Open an issue or start a discussion!
