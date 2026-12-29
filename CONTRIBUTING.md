# Contributing to MixtureKit

Thanks for helping make MixtureKit better! Bug reports, new model families, native export
targets, Studio presets, recipes, and docs fixes are all welcome.

## High-Impact First PRs

Looking for a great place to jump in? These self-contained contributions have high community impact:

- **Add a new native export target** in `MixtureKit/export.py` (e.g., `DeepseekV3ForCausalLM`, `PhiMoEForCausalLM`, or `Llama4ForConditionalGeneration`) with parity tests in `tests/test_export.py`.
- **Add a new model family** to `tests/conftest.py` (`family_config`) and verify Traditional, BTX, and BTS forward/generation parity.
- **Contribute a community MoE recipe** under `examples/configs/` (e.g., domain-specific Qwen3, Llama 3, or Gemma 3 LoRA-to-MoE configs) or a preset to `MixtureKit/init_cmd.py`.
- **Add an Instant Demo preset** to MixtureKit Studio (`web/src/demoData.ts`) showcasing interesting domain or multilingual token routing.
- **Add a `lm-eval` benchmark recipe** in `examples/` comparing parent experts against calibrated/trained MoEs.

## Report a bug or ask for a feature

Open an [issue](https://github.com/MBZUAI-Paris/MixtureKit/issues/new/choose). For a bug,
include `mixturekit doctor`, the build configuration (YAML), and the full error. A failing
case with tiny models (see `tests/conftest.py`) is the fastest path to a fix.

For larger changes (a new composition method or CLI command), open an issue first so we can
align on the design.

## Development setup

```bash
git clone https://github.com/MBZUAI-Paris/MixtureKit && cd MixtureKit
pip install -e ".[test,studio]"
pytest                                # CPU, tiny models built on the fly, no download
ruff check MixtureKit tests
```

Frontend (MixtureKit Studio — React 19 + TypeScript + Tailwind v4):

```bash
cd web
npm ci
npm run build                         # runs tsc --noEmit && vite build -> MixtureKit/_studio_dist/
```

Documentation:

```bash
pip install -e ".[doc]"
sphinx-build -W docs docs/_build/html
```

## Pull requests

- Keep each PR focused on one change, with a test that fails without it.
- Tests run on CPU with tiny models from `tests/conftest.py`: no downloads, no GPU required.
- CI tests `transformers` **4.52 through 5.27+**, `ruff`, Sphinx `-W`, and the `web/` TypeScript build.
- Merged checkpoints must keep loading **without** MixtureKit installed: `MixtureKit/modeling_template.py` only uses `torch` and `transformers`.
- Update the matching docs page in `docs/` (and `docs/llms.txt` for new CLI/API flags).

## Architecture quick map

- `MixtureKit/MoeExperts.py` & `_streaming.py` & `_lora.py` — tensor-by-tensor streaming composition & zero-disk LoRA fusion (`build_moe`).
- `MixtureKit/modeling_template.py` — standalone MoE runtime written next to merged checkpoints.
- `MixtureKit/calibrate.py`, `train.py`, `training.py` — closed-form calibration & distributed router training.
- `MixtureKit/routing.py`, `steer.py`, `studio_api.py`, `web/` — routing analytics, SteerMoE steering, and MixtureKit Studio.
- `MixtureKit/export.py`, `serve.py`, `vllm_plugin.py`, `quant_audit.py` — native HF export, GGUF/imatrix, vLLM plugin, and quantization auditing.

By contributing, you agree that your contributions are released under the
[BSD 3-Clause License](LICENSE).
