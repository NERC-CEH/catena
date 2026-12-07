# This project's recipes. `copier update` never writes this file; the recipes it
# maintains are in `template.just`, imported below. A recipe here with the name
# of one there replaces it, and then no longer receives template changes.
#
# To add a step without replacing a recipe, redefine its hook:
#   pre-docs: generate     runs `generate` before `docs` builds
#   pre-release: check     runs `check` before `release` tags

# On import, Hamilton loads an extension for every library it finds installed,
# pulling in matplotlib and dask.dataframe, which catena does not use through
# Hamilton. Skipping that saves about 0.6 s on each import of catena.
export HAMILTON_AUTOLOAD_EXTENSIONS := "0"

import 'template.just'
