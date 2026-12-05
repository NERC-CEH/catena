# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "marimo>=0.23.16",
#     "ukceh-catena @ git+https://github.com/NERC-CEH/catena@v0.1.0",
# ]
# ///
# ruff: noqa: B018, E501, F841, RUF001, RUF003, RUF100

import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    # Example

    This is a [marimo](https://marimo.io/) notebook, rendered here as a page of the documentation, outputs included.
    It declares its own dependencies, this package among them, so you can download it and run it with `uv run example.py`, or open it in marimo with `uvx marimo edit --sandbox example.py`.
    """)


@app.cell
def _():
    from catena import greet

    greet("marimo")
    return (greet,)


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    Cell outputs are captured in the exported Markdown, so the documentation cannot drift from what the code actually does.
    """)


@app.cell
def _(greet):
    [greet(name) for name in ("one", "two", "three")]


@app.cell
def _():
    import marimo as mo

    return (mo,)


if __name__ == "__main__":
    app.run()
