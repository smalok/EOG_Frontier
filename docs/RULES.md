# Coding Rules & Guardrails

## General
- **Strict typing:** TypeScript `strict: true` with `noUncheckedIndexedAccess: true` (zero `any` unless strictly justified in a comment). Python code uses full type annotations compatible with `mypy --strict` and Pydantic v2 models over untyped dicts.
- **File modularity:** Keep files focused (~300 lines max target; split cleanly when growing). One React component per file (`PascalCase.tsx`).
- **No leftover debug output:** Use structured logging in Python (`logging`), zero stray `console.log` in production frontend code.
- **No silent errors:** Never use bare `except:` in Python or empty `catch {}` in TypeScript. Surface structured errors and log server-side details without leaking internals to clients.

## Naming
- Python files/functions/variables/DB columns: `snake_case`; classes/Pydantic schemas: `PascalCase`; constants: `UPPER_SNAKE_CASE`.
- TS/React components: `PascalCase.tsx`; hooks/utilities/store slices: `camelCase.ts` or `kebab-case.ts`; API routes: `kebab-case`.

## Domain Safety & Clinical Invariants
1. **No single-pass confirmed alerts:** Only `TwoStageVerificationEngine` may emit `outcome="confirmed"`, and only after Gate 1 AND all 3 Gate 2 audits pass.
2. **2-channel production lock:** Production EOG screening accepts strictly `[H-EOG, V-EOG]` at 250 SPS (`CONFIG1 = 0x96`) by default; unused channels CH3–CH8 are powered down (`0x81`).
3. **Training/production isolation:** `backend/app/ml/` must never import from `training/` or reference `data/raw/` / `data/processed/`.
4. **Biometric privacy:** Every patient read/export/delete endpoint writes an `audit_logs` entry. Secondary use (insurance underwriting) and auxiliary use (behavioral/social correlation) are forbidden by code and schema.
5. **Hardware safety disclosure:** Never describe the ADS1299EEGFE-PDK + MMB0 evaluation kit as IEC 60601-1 certified.
6. **Honest preview states:** Untrained ML scaffolds and synthetic UI preview waveforms must carry explicit `is_untrained_scaffold` / `Simulated preview` flags.

## Testing & Hygiene
- Secrets strictly in `.env` (never committed). Validate all inputs server-side (Pydantic v2) and client-side.
- Run real verification checks after edits:
  - Backend / ML: `pytest -v --tb=short` (and `ruff check .` if installed)
  - Frontend: `npx tsc --noEmit && npm run lint && npx vitest run && npm run build`
- Never commit `*.h5`, `*.pt`, `*.pth`, `*.ckpt`, `*.onnx`, `data/raw/`, `data/processed/`, `*.log`, `.env`, `__pycache__/`.
