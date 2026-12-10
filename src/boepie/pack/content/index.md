# Radio interferometry data reduction: guides

A selective map of the guides this pack files in kennis's `notes`, under
`radio-data-reduction/`. Read this note first, then `read` the one guide
that matches the question - do not read the whole tree.

## Where to look

| Question | Where to look |
|---|---|
| "What are this cab's parameters, defaults or choices?" | boepie's `get_cab_schema`, `get_cab_docs`, `get_cab_params` - live and authoritative, never these guides |
| "What does this MeasurementSet hold?" | boepie's `get_ms_summary`, `get_ms_info`, `get_ms_fields` |
| "How do I structure this pipeline or task?" | `playbooks/` |
| "What does this recipe-language feature mean, and how do I write it?" | `concepts/` |
| "What does this cab do, when do I reach for it, what goes wrong?" | `cabs/` |
| "How do I use stimela, QuartiCal or WSClean itself?" | kennis `search` in `docs` |
| "Why does this algorithm behave this way?" | kennis `search` in `literature`, by the citekey a guide cites |

## Layout

- `concepts/` - recipe language, substitution, backends, loops, file staging
- `playbooks/` - task-to-cab strategies: continuum imaging, self-calibration,
  flagging, cross-calibration
- `cabs/` - what, when and gotchas per cab; no parameter tables; cites papers
  by citekey

## Rule

Parameter values, defaults and choices are never written here: they change
with the installed cult-cargo and would go stale without notice. Get them
from boepie's cab tools, and read these guides for strategy and concepts
only.
