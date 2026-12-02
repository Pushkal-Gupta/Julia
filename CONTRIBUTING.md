# Contributing to ImageLab

ImageLab is a Julia package of image-processing operators written from scratch:
convolution, padding, edges, Canny, pyramids, features, optical flow, colour and more. It
is also how the owner is learning Julia, so the code favours a readable naive version,
proven by tests, over a thin wrapper around `Images.jl`.

## What is welcome

- **Bug fixes**, with a test that fails before the fix.
- **More tests** on tiny, hand-checkable inputs, especially for properties a docstring
  claims ("sums to 1", "perfect reconstruction") that nothing asserts yet.
- **Examples** in `examples/` that exercise existing operators and write their output to
  `artifacts/`.
- **Documentation fixes** in docstrings, `docs/concepts/` or the README where they
  disagree with the code.
- **Measurements** from running `examples/11_performance_lab.jl` on other hardware or
  Julia versions, posted in an issue.

## Open an issue first for

- **New submodules or ROADMAP chunks**, including the "Stretch" items in `ROADMAP.md`.
  Those are the owner's learning plan, so check before starting one.
- **Changes to public names**: anything exported from a submodule or from `ImageLab`.
  The examples and tests depend on them.
- **New dependencies.** Every package in `Project.toml` is justified in the README's
  "House rules"; a new one needs the same justification.
- Large refactors, or generalising a struct before it has three real callers.

## Setup

You need Julia 1.10 or newer (`[compat]` in `Project.toml`).

```bash
julia --project=. -e 'using Pkg; Pkg.resolve(); Pkg.instantiate()'
```

`Manifest.toml` is gitignored; do not commit it.

## Running tests and examples

```bash
julia --project=. test/runtests.jl                       # full test suite
julia --project=. examples/01_first_convolutions.jl      # any example, by number
```

Each example writes PGM/PPM files into `artifacts/<example name>/`. Open them and look:
the house rule is that type-checking is not enough.

## Making a change

1. Fork the repo and create a branch from `main`.
2. Keep the pull request small and focused on one operator or fix.
3. In the description, say what changed, how you checked it (tests, and which example you
   ran and looked at), and link the issue.

Rules specific to this repo, from the README's house rules:

- **Naive first.** Write the straightforward version and prove it on tiny inputs.
  Optimisation waits until a benchmark says it matters.
- **Every functional change ships with a test.** Add a `test/test_<module>.jl` file for a
  new submodule and `include` it from `test/runtests.jl`.
- **Every new operator chunk writes at least one image** into `artifacts/<topic>/` from an
  example script, so you can see what it does.
- **Follow the image convention**: `Matrix{<:Real}`, floats in `[0, 1]`, row index = y
  (top to bottom), column index = x (left to right).
- **Do not commit generated images.** `artifacts/` is gitignored except `.gitkeep` and
  `artifacts/curated/`.
- **Do not wrap `Images.jl`** or another image package to replace an operator the repo
  builds itself.
- A new chunk gets a concept note in `docs/concepts/NN-topic.md` and a line in
  `ROADMAP.md`. Leave those for the owner if you are unsure.

## Reporting bugs

Open an issue with:

- the output of `julia --version` and your OS;
- a minimal snippet (a `Synth` image is ideal) that shows the problem;
- what you expected, what you got, and the full error or the wrong output.

## License

By contributing, you agree that your contributions will be licensed under the same license as
this project (see [LICENSE](LICENSE)).
