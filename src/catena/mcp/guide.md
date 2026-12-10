catena runs data pipelines described by a TOML config.
A config names node modules, the data files to load as `[inputs.*]`, and the nodes to write as `[outputs.*]`.
Each node is a Python function, and its parameters are the nodes or inputs it consumes.
Nodes declare contracts on what they consume and produce: unit, dims, coords, dtype and time frequency.
catena checks every contract across the whole pipeline before anything runs, so a dry run is cheap and a run is not.

Work in this order:

1. Find what is available: `list_modules` for installed node modules, and `list_files` for data files, `.py` node modules and existing configs in the workspace.
2. Read the modules with `describe_modules`.
   Its `data_inputs` are what a config must load from files, and each node's inputs show the contracts they declare.
3. Read the candidate data files with `describe_dataset`, and match their variables to the data inputs by meaning, units, dims and time frequency.
4. Start a config with `scaffold_config`, then edit it with `write_config`.
5. Fix every fault the dry run reports, then write the config again.
   Repeat until the report says `ok`.
6. Run it with `run_pipeline`, only if the task asks for results.
   A run that has not finished when the call returns keeps going: follow it with `job_status`, and stop it with `cancel_job` if it is no longer wanted.
   Check the outputs it reports, such as their units and time axes, against what was asked for.

Writing a config:

- A config that reads one file may use a single `[inputs]` section, with a `path` and a `vars` list; its variables become nodes of the same name.
  `scaffold_config` writes this form.
- To read several files, use one `[inputs.<label>]` section per file.
  A labelled section names each node `<variable>_<label>`, so set `suffix = ""` on it for the bare names the modules consume.
- To load a file variable under another node name, make `vars` a table: `{ node_name = "file_variable" }`.
- A config that writes one file may use a single `[outputs]` section, with a `path` and the `vars` (node names) to write.
  A labelled `[outputs.<label>]` section adds the same `_<label>` suffix to each name in a `vars` list, so set `suffix = ""` on it too.
- A `.py` module in the workspace needs a section with `_import_path = "<path to the module, relative to the config>"`.
  Its section label is yours to choose.
  Only a module that `list_modules` lists is named by its section label alone, with no `_import_path`.
- A module's settings go in its section, under the keys `describe_modules` lists.
- Paths in a config resolve against the config's own directory.

A dry run that passes does not prove the science is right.
Contracts catch mismatched units, dims and frequencies, not a wrong choice of variable that happens to match.
Say which choices you made and why.
