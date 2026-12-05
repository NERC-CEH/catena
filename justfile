# Run the quick check suite: lint, typecheck, test, run notebooks, docs (without re-exporting the notebooks).
_:
  @just lint typecheck test check-notebooks docs

# Order matters: `marimo check --fix` prunes cell return tuples, which can
# strand an import, so it must run before `ruff check --fix` reports the F401;
# the reverse order needs two passes. Without `--strict`, `marimo check` exits 0
# on runtime, formatting and WASM findings and fails only on a broken
# dependency graph. It is given the notebooks only, because it fails on any
# other `.py` file.
[doc('Format and lint using ruff, and lint the notebooks using marimo.')]
[group('check')]
lint:
  #!/usr/bin/env bash
  set -euo pipefail
  nbs=()
  while IFS= read -r p; do nbs+=("$p"); done < <(just _notebook-paths)
  ruff format
  [[ -z ${nbs[*]-} ]] || marimo check --fix "${nbs[@]}"
  ruff check --fix
  [[ -z ${nbs[*]-} ]] || marimo check --strict "${nbs[@]}"

# Variant of `lint` that doesn't cause any changes to files (for CI).
[group('check')]
lint-check:
  #!/usr/bin/env bash
  set -euo pipefail
  nbs=()
  while IFS= read -r p; do nbs+=("$p"); done < <(just _notebook-paths)
  ruff format --check
  ruff check
  [[ -z ${nbs[*]-} ]] || marimo check --strict "${nbs[@]}"

# The only gate for non-canonical cell signatures: `marimo check` reports
# nothing about them.
[doc("Assert the notebooks are in marimo's canonical form.")]
[group('check')]
check-canonical:
  #!/usr/bin/env bash
  set -euo pipefail
  nbs=()
  while IFS= read -r p; do nbs+=("$p"); done < <(just _notebook-paths)
  [[ -n ${nbs[*]-} ]] || exit 0
  marimo check --fix "${nbs[@]}"
  git diff --exit-code -- "${nbs[@]}"

# The only execution gate: `marimo-md-export` prints an error but exits 0 when
# a cell raises.
[doc('Run notebooks against the working tree. args: notebook paths, all if none')]
[group('check')]
[positional-arguments]
check-notebooks *paths:
  #!/usr/bin/env bash
  set -euo pipefail
  paths=$(just _notebook-paths "$@")
  [[ -n $paths ]] || exit 0
  while read -r p; do
    just _notebook-env "$p" -- python "$p" </dev/null
  done <<< "$paths"

# Run static type checker.
[group('check')]
typecheck:
  pyright

# Run the test suite using pytest.
[group('test')]
test:
  pytest

# Run tests with coverage report.
[group('test')]
test-cov:
  pytest --cov=catena --cov-report=term-missing --cov-fail-under=90

# Run doctest examples embedded in source docstrings.
[group('test')]
doctest:
  pytest --doctest-modules src/catena

[doc('Edit a notebook in marimo, against the working tree. arg: its path')]
[group('notebooks')]
[positional-arguments]
edit path:
  #!/usr/bin/env bash
  set -euo pipefail
  p=$(just _notebook-paths "$1")
  just _notebook-env "$p" -- marimo edit --no-sandbox "$p"

# The metadata names this package as a reader installs it, never by path: the
# recipes swap in the working tree (see `_notebook-env`). The tag is the current
# version's; `pin-notebooks` moves it at each release.
[doc('Create a marimo notebook, with script metadata and ruff exemptions. arg: its path')]
[group('notebooks')]
[positional-arguments]
new-notebook path:
  #!/usr/bin/env bash
  set -euo pipefail
  p=${1#./}
  [[ $p == *.py ]] || { echo "a notebook path ends in .py: $p" >&2; exit 1; }
  [[ ! -e $p ]] || { echo "$p already exists" >&2; exit 1; }
  case $p in
    src/* | tests/* | docs/*) echo "notebooks cannot live in src/, tests/ or docs/: $p" >&2; exit 1 ;;
  esac
  python=$(python -c "import tomllib; print(tomllib.load(open('pyproject.toml', 'rb'))['project']['requires-python'])")
  marimo=$(marimo --version)
  pkg="ukceh-catena @ git+https://github.com/NERC-CEH/catena@v$(uv version --short)"
  mkdir -p "$(dirname "$p")"
  cat > "$p" <<EOF
  # /// script
  # requires-python = "$python"
  # dependencies = [
  #     "marimo>=$marimo",
  #     "$pkg",
  # ]
  # ///
  # ruff: noqa: B018, E501, F841, RUF001, RUF003, RUF100

  import marimo

  __generated_with = "$marimo"
  app = marimo.App(width="medium")


  @app.cell(hide_code=True)
  def _(mo):
      mo.md("""
      # $(basename "$p" .py)
      """)


  @app.cell
  def _():
      import marimo as mo

      return (mo,)


  if __name__ == "__main__":
      app.run()
  EOF
  # Into whatever form the installed marimo and ruff consider canonical.
  marimo check --fix "$p" >/dev/null || true
  ruff format --quiet "$p"
  echo "created $p; open it with: just edit $p"

# A notebook is any `.py` file outside src/, tests/ and docs/ that defines
# `app = marimo.App(`, so notebooks can live anywhere, with helper modules beside
# them. Candidates come from git, which skips .venv and anything ignored, or
# from `find` before `git init`. Prints the given paths, each checked to be a
# notebook, or every notebook if none.
[private]
[positional-arguments]
_notebook-paths *paths:
  #!/usr/bin/env bash
  set -euo pipefail
  if git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    files=$(git ls-files --cached --others --exclude-standard -- '*.py' \
      ':(exclude)src/' ':(exclude)tests/' ':(exclude)docs/')
  else
    files=$(find . -name '.?*' -prune -o -name venv -prune -o -name '*.py' -print \
      | sed 's|^\./||' | grep -Ev '^(src|tests|docs)/' || true)
  fi
  found=$(while IFS= read -r f; do
    if [[ -f $f ]] && grep -qE '^app = marimo\.App\(' "$f"; then echo "$f"; fi
  done <<< "$files" | sort)
  if [[ $# -eq 0 ]]; then
    [[ -z $found ]] || echo "$found"
    exit 0
  fi
  for p in "$@"; do
    p=${p#./}
    if ! grep -qxF -- "$p" <<< "$found"; then
      echo "not a marimo notebook: $p; found:" $found >&2
      exit 1
    fi
    echo "$p"
  done

# Run `uv run <args>` in the environment a notebook's inline script metadata
# declares, minus this package, which comes from the working tree instead: the
# metadata names a published copy, which may not exist yet or be unreachable.
# Other `[tool.uv.sources]` in the metadata are not carried over.
[private]
[positional-arguments]
_notebook-env notebook *args:
  #!/usr/bin/env bash
  set -euo pipefail
  reqs=$(mktemp)
  trap 'rm -f "$reqs"' EXIT
  python - "$1" "ukceh-catena" > "$reqs" <<'EOF'
  import re
  import sys
  import tomllib

  path, own = sys.argv[1], sys.argv[2]
  block = re.search(
      r"(?m)^# /// script$\s(?P<content>(^#(| .*)$\s)+)^# ///$",
      open(path, encoding="utf-8").read(),
  )
  if block is None:
      sys.exit(f"{path}: no inline script metadata (# /// script)")
  meta = tomllib.loads(
      "".join(
          line[2:] if line.startswith("# ") else line[1:]
          for line in block["content"].splitlines(keepends=True)
      )
  )

  def norm(name):
      return re.sub(r"[-_.]+", "-", name).lower()

  for dep in meta.get("dependencies", []):
      name = re.match(r"\s*([A-Za-z0-9][A-Za-z0-9._-]*)", dep)
      if name is None or norm(name[1]) != norm(own):
          print(dep)
  EOF
  shift
  uv run --quiet --no-project --with-requirements "$reqs" --with-editable . "$@"

# Build the documentation using Zensical. Does not re-export the notebooks.
[group('docs')]
docs:
  zensical build

# Each `<path>.py` is written to `docs/notebooks/<path>.md`, less any leading
# `notebooks/`: `notebooks/example.py` to `docs/notebooks/example.md`.
[doc('Export notebooks to markdown with their rendered outputs. args: notebook paths, all if none')]
[group('docs')]
[positional-arguments]
docs-notebooks *paths:
  #!/usr/bin/env bash
  set -euo pipefail
  paths=$(just _notebook-paths "$@")
  [[ -n $paths ]] || exit 0
  while read -r p; do
    rel=${p#notebooks/}
    out="docs/notebooks/${rel%.py}.md"
    mkdir -p "$(dirname "$out")"
    just _notebook-env "$p" --with marimo-md-export -- \
      marimo-md-export "$p" "$out" </dev/null
  done <<< "$paths"

# Serve the documentation locally with live reload. Does not re-export the notebooks.
[group('docs')]
docs-serve:
  zensical serve

# Pin the uv hook and uv_build to the installed uv, update the other hooks, relock.
[group('maintain')]
bump:
  #!/usr/bin/env bash
  set -euo pipefail
  v=$(uv self version --short)
  IFS=. read -r major minor _ <<< "$v"
  floor="$major.$minor.0"
  cap="$major.$((minor + 1)).0"
  pre-commit autoupdate \
    --repo https://github.com/astral-sh/ruff-pre-commit \
    --repo https://github.com/RobertCraigie/pyright-python \
    --repo https://github.com/jmarshrossney/desphinx
  sed -i.bak -E "/astral-sh\/uv-pre-commit/,/rev:/ s/(rev:[[:space:]]*)v?[0-9.]+/\1$v/" \
    .pre-commit-config.yaml
  sed -i.bak -E "s/uv_build>=[0-9.]+,<[0-9.]+/uv_build>=$floor,<$cap/" pyproject.toml
  rm .pre-commit-config.yaml.bak pyproject.toml.bak
  grep -q "rev: $v$" .pre-commit-config.yaml \
    || { echo "uv-pre-commit rev not rewritten in .pre-commit-config.yaml" >&2; exit 1; }
  grep -q "uv_build>=$floor,<$cap" pyproject.toml \
    || { echo "uv_build requirement not rewritten in pyproject.toml" >&2; exit 1; }
  uv lock
  # A uv inside the range builds with its own backend and skips resolving
  # uv_build; forcing PEP 517 checks what other frontends and uv versions see.
  uv build --force-pep517 --wheel --out-dir "$(mktemp -d)" >/dev/null \
    || { echo "uv_build>=$floor is not installable; it may be newer than the exclude-newer cutoff" >&2; exit 1; }
  git --no-pager diff --stat

# Tag the pyproject.toml version and publish it as a GitHub release.
[group('release')]
release:
  #!/usr/bin/env bash
  set -euo pipefail
  v=$(uv version --short)
  [[ $v != *dev* ]] || { echo "refusing to release dev version $v" >&2; exit 1; }
  [[ $(git branch --show-current) == main ]] || { echo "not on main" >&2; exit 1; }
  git diff --quiet HEAD || { echo "uncommitted changes" >&2; exit 1; }
  git fetch --quiet origin main
  [[ $(git rev-parse HEAD) == $(git rev-parse origin/main) ]] \
    || { echo "main differs from origin/main" >&2; exit 1; }
  gh auth status >/dev/null || { echo "gh is not logged in" >&2; exit 1; }
  stale=$(just _notebook-paths | xargs -r grep -l "github.com/NERC-CEH/catena@v" \
    | xargs -r grep -L "@v$v\"" || true)
  [[ -z $stale ]] || { echo "notebooks not pinned to v$v (run \`just pin-notebooks\` and commit):" $stale >&2; exit 1; }
  pre=()
  [[ ! $v =~ (a|b|rc)[0-9]+$ ]] || pre=(--prerelease)
  git tag -a "v$v" -m "v$v"
  git push origin "v$v"
  gh release create "v$v" --verify-tag --generate-notes ${pre[@]+"${pre[@]}"}

# A downloaded notebook installs the package from the tag its metadata names, so
# each release moves that tag forward; `release` refuses until this is committed.
[doc('Pin every notebook to the release tag of the current version.')]
[group('release')]
pin-notebooks:
  #!/usr/bin/env bash
  set -euo pipefail
  v=$(uv version --short)
  paths=$(just _notebook-paths)
  [[ -n $paths ]] || exit 0
  while read -r p; do
    sed -i.bak -E 's#(github\.com/NERC-CEH/catena)@v[^"]*#\1@v'"$v"'#' "$p"
    rm "$p.bak"
  done <<< "$paths"
  git --no-pager diff --stat -- $paths

# Project-specific recipes go in this file, which the template never writes, so
# `copier update` cannot conflict with them. They are listed alongside these,
# but cannot override them.
import? 'catena.just'
