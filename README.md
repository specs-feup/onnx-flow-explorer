# onnx-flow-template

Standard TypeScript repository template for the **`@specs-feup/onnx-flow`** ecosystem (`onnx-flow-hw`, `onnx-flow-atlas`, `onnx-flow-cli`, `onnx-flow-explorer`, `onnx-flow-examples`).

Matches `@specs-feup/onnx-flow`'s exact tooling:
- **Node.js >= 20** + native ESM (`"type": "module"`, `NodeNext`)
- **TypeScript 5.7** with strict compiler flags (`strict`, `exactOptionalPropertyTypes`, `noImplicitOverride`, `noPropertyAccessFromIndexSignature`)
- **ESLint 9** flat config (`typescript-eslint` v8 type-aware rules) + **Prettier 3**
- **Vitest 5** with v8 coverage (`test/unit/` & `test/integration/`)
- **Husky + lint-staged** pre-commit hook and **GitHub Actions CI** (also callable as a reusable workflow)

---

## Using This Template

1. On GitHub, click **"Use this template" → "Create a new repository"** (or run `gh repo create specs-feup/<new-repo> --template specs-feup/onnx-flow-template --clone`).
2. Update `package.json`:
   - `name` (`@specs-feup/<new-repo>`)
   - `description`, `repository`, `homepage`, `keywords`, and `bin` (if CLI)
3. Replace `src/index.ts`, `test/unit/smoke.test.ts`, `README.md`, and `CHANGELOG.md`.
4. Install and verify:

```bash
npm install
npm run typecheck
npm run lint:check
npm run build
npm test
```

### Local Co-Development with `../onnx-flow`

```bash
npm run use:local   # Link against local sibling ../onnx-flow checkout
npm run use:npm     # Restore published @specs-feup/onnx-flow from npm
```

### Reusable GitHub Actions CI (Optional)

Existing ecosystem repositories can call this repository's CI directly instead of duplicating workflow YAML:

```yaml
name: CI
on:
  push:
    branches: [main, master]
  pull_request:
    branches: [main, master]

jobs:
  ci:
    uses: specs-feup/onnx-flow-template/.github/workflows/ci.yml@main
    with:
      install-graphviz: false
```

---

## License

Licensed under the **Apache 2.0 License**.
