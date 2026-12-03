# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Exposed `recipeSelection` (`"isa-guided" | "priority"`) in `ExplorerConfig`, profile resolution, decomposition options, and pass execution.
- Upgraded `ExplorerSession.getOpportunities()` to aggregate `DiscoverableGraphPass` opportunities across `ConvBnFolding`, `Canonicalization` (`allMatchingRecipes: true`), `MatrixTileLowering`, `VectorLoopLowering`, `LoopFusionMatcher`, and `LoopTiling`, and passed `targetProfile`/`schedule` into `MatrixTileLoweringPass`.
- Added cascade and node-level selective undo APIs (`getDependentSteps`, `undoStepCascade`, `canUndoNode`, `undoNode`, `undoNodeCascade`, `getSourceNodes`) on `ExplorerSession` and REST endpoints (`POST /api/sessions/:sessionId/undo-step/:stepIndex?cascade=true`, `POST /api/sessions/:sessionId/undo-node/:nodeId`), plus `blockingStepIndices`/`dependentStepIndices` on history summaries and `sourceNodes`/`undoCheck` on lineage responses.
- Updated web TypeScript types (`web/src/types/Onnx.ts`) and API client (`web/src/api/api.ts`) for `recipeSelection`, cascade undo, and node-level undo.

### Fixed
- Removed duplicate `/api/sessions/:sessionId/initial` and `/api/sessions/:sessionId/validate` route registrations in `ExplorerServer.ts`.

## [0.1.0] - 2026-11-29

### Added
- Initial repository setup from `onnx-flow-template`.
