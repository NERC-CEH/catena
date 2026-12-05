# On import, Hamilton loads an extension for every library it finds installed,
# pulling in matplotlib and dask.dataframe, which catena does not use through
# Hamilton. Skipping that saves about 0.6 s on each import of catena.
export HAMILTON_AUTOLOAD_EXTENSIONS := "0"

# Fail if a runtime dependency allows a pre-release, which a stable release must not.
[group('release')]
stable-deps:
  #!/usr/bin/env python
  import re, sys, tomllib
  project = tomllib.load(open("pyproject.toml", "rb"))["project"]
  extras = project.get("optional-dependencies", {}).values()
  deps = project.get("dependencies", []) + [d for group in extras for d in group]
  pre = [d for d in deps if re.search(r"\d(a|b|rc|\.?dev)\d", d)]
  if pre:
      print("a stable release cannot depend on pre-releases:", file=sys.stderr)
      print(*(f"  {d}" for d in pre), sep="\n", file=sys.stderr)
      sys.exit(1)
