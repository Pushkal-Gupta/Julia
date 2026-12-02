# AGENTS.md

## Project

ImageLab: a Julia package of image-processing operators built from scratch (convolution,
padding, edges, Canny, filters, features, pyramids, optical flow, colour, a tiny ray
tracer, differentiable filters). The point is understanding, not wrapping `Images.jl`:
keep the naive, readable implementation as the reference and test everything against it.

## Setup

```bash
julia --project=. -e 'using Pkg; Pkg.resolve(); Pkg.instantiate()'
```

Julia >= 1.10. `Manifest.toml` is gitignored.

## Commands

```bash
julia --project=. test/runtests.jl                    # full suite; includes every test/test_*.jl
julia --project=. examples/06_canny_pipeline.jl       # run one example; writes to artifacts/06_canny_pipeline/
julia --project=. examples/14_real_image_pipeline.jl path/to/image.png   # optional PNG argument
```

There is no CI, linter or formatter config in the repo.

## Layout

- `Project.toml`: package `ImageLab`, deps and compat.
- `src/ImageLab.jl`: top-level module; `include`s each file and re-exports the submodules.
- `src/<name>.jl`: one submodule per file (`Synth`, `Kernels`, `Padding`, `Convolution`,
  `Edges`, `Filters`, `Features`, `Pyramids`, `Metrics`, `LinAlgView`, `Viz`, `PNM` in
  `io.jl`, `Photos`, `RayTracer`, `AutoDiff`, `Flow`, `Color`).
- `test/runtests.jl`: one top-level `@testset` that `include`s `test/test_<module>.jl`.
- `examples/NN_topic.jl`: numbered scripts; each writes PGM/PPM output to `artifacts/NN_topic/`.
- `docs/concepts/NN-topic.md`: one write-up per chunk.
- `ROADMAP.md`: chunk status and the "Stretch" list of open ideas.
- `artifacts/`: generated images, gitignored except `.gitkeep` and `curated/`.

## Conventions

- Images are `Matrix{<:Real}`: floats in `[0, 1]` or `UInt8` in `[0, 255]`; row = y (top to
  bottom), column = x (left to right). Colour images are `(R, G, B)` tuples of `Matrix{Float64}`.
- Padding modes are symbols: `:zero`, `:replicate`, `:reflect`, `:symmetric`, `:circular`, `:valid`.
- Every submodule starts with a docstring explaining what it is and why; exported
  functions have docstrings. Sibling modules are imported with `using ..Name: fn`.
- Tests use `Test` (`@testset`, `@test`, `≈` with explicit `atol` where needed) on small
  synthetic inputs from `Synth`. Temporary files go through `tempname()`.
- Example scripts start with a header comment: what the script does, the command to run
  it, and the list of files it writes.

## Rules / don't

- Naive version first; optimise only when a benchmark shows it matters, and keep the naive
  version as the reference the fast one is tested against.
- Every functional change ships with a test. If a docstring states a property, a test asserts it.
- Every new operator chunk writes at least one image into `artifacts/<topic>/` via an example.
- Do not add a dependency without justifying it in the README's "House rules" list.
- Do not wrap `Images.jl` (or similar) in place of an operator the repo implements.
- Do not generalise a struct until three real callers need the same shape.
- Do not rename or remove exported names without an issue; examples and tests use them.
- Do not commit `Manifest.toml` or anything in `artifacts/` except `curated/`.
- A new submodule needs: `src/<name>.jl`, an `include` and `using .Name` plus the export
  in `src/ImageLab.jl`, `test/test_<name>.jl` included from `test/runtests.jl`.

## Before you finish

```bash
julia --project=. test/runtests.jl
julia --project=. examples/<the example that exercises your change>.jl   # then look at the output in artifacts/
git status   # no Manifest.toml, no artifacts/ output
```
