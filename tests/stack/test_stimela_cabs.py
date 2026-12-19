"""Tests for the cab schema layer, over the real installed stimela libraries.

These run against whatever cult-cargo is installed rather than a fixture,
because the thing worth testing is exactly the boundary boepie used to get
wrong: how stimela's own `Cab.finalize` presents a cab, versus how boepie
reads it. A fixture would have agreed with the broken implementation just as
happily as with the fixed one.

Loading the config costs about ten seconds cold, so the session-scoped
fixture below pays it once for the whole file.
"""

from __future__ import annotations

import itertools

import pytest

from boepie.stimela import cabs
from boepie.stimela.cabs import cab_docs, list_cabs
from boepie.stimela.configuration import LoadedConfig, loaded_config
from boepie.stimela.runner import load_cab_schema


@pytest.fixture(scope="session")
def library_config() -> LoadedConfig:
    """The configured stimela libraries, loaded once for the whole session."""
    return loaded_config()


# ---------------------------------------------------------------------------
# Nested parameter groups
#
# The regression this module exists for: boepie's own YAML reader skipped any
# parameter whose value was a mapping of mappings, calling it a "namespace
# container". Those are stimela's nested parameter groups, and `Cab.finalize`
# flattens them to dotted names. quartical came back with zero inputs.
# ---------------------------------------------------------------------------


def test_quartical_exposes_its_nested_parameter_groups(library_config: LoadedConfig):
    schema = load_cab_schema("quartical", config=library_config)
    assert schema.inputs, "quartical resolved to an empty schema"
    assert "input_ms.path" in schema.inputs


def test_a_nested_group_member_keeps_its_dtype_and_description(library_config: LoadedConfig):
    schema = load_cab_schema("quartical", config=library_config)
    param = schema.inputs["input_ms.data_column"]
    assert param.dtype == "str"
    assert param.info


def test_wsclean_exposes_its_multi_group(library_config: LoadedConfig):
    schema = load_cab_schema("wsclean", detail="obscure", config=library_config)
    assert "multi.chan" in schema.inputs


def test_a_cab_that_declares_inputs_never_projects_to_an_empty_schema(
    library_config: LoadedConfig,
) -> None:
    """No cab loses every parameter on the way through the projection.

    An empty schema was how the old reader failed - silently, and only for
    the cabs whose parameters were grouped, so a spot check would have
    missed it. The comparison is against the raw config node rather than a
    fixed list, so this keeps holding as cult-cargo changes.

    Checked at `hidden`: a cab whose only parameter is implicit
    (`astropy.test-host-cache`) is correctly empty at the default ceiling.
    A cab that declares no inputs at all (`astropy.test-internal-cache`, a
    parameterless diagnostic) is not a counterexample and is skipped.
    """
    empty = []
    for definition in library_config.cab_definitions():
        declared = library_config.config.cabs[definition.name].get("inputs")
        if not declared:
            continue
        try:
            schema = load_cab_schema(definition.name, detail="hidden", config=library_config)
        except Exception:
            # A cab stimela itself rejects is a separate concern, covered in
            # test_stimela_configuration.py.
            continue
        if not schema.inputs:
            empty.append(definition.name)
    assert not empty, f"cabs that declare inputs but project to none: {empty}"


# ---------------------------------------------------------------------------
# Detail levels
# ---------------------------------------------------------------------------


def test_detail_levels_are_nested(library_config: LoadedConfig):
    levels = ["required", "optional", "implicit", "obscure", "hidden"]
    seen: list[set[str]] = [
        set(load_cab_schema("wsclean", detail=level, config=library_config).inputs)
        for level in levels
    ]
    for narrower, wider in itertools.pairwise(seen):
        assert narrower <= wider


def test_default_detail_hides_obscure_parameters(library_config: LoadedConfig):
    default = load_cab_schema("wsclean", config=library_config)
    assert "multi.chan" not in default.inputs


def test_required_detail_keeps_only_required_inputs(library_config: LoadedConfig):
    schema = load_cab_schema("wsclean", detail="required", config=library_config)
    assert schema.inputs
    assert all(param.required for param in schema.inputs.values())


# ---------------------------------------------------------------------------
# Projection details that leak into output when they go wrong
# ---------------------------------------------------------------------------


def test_an_unset_default_is_none_not_the_scabha_sentinel(library_config: LoadedConfig):
    """scabha marks 'no default' with the UNSET *class*, not None.

    Read naively it renders into MCP output as the literal text
    `<class 'scabha.basetypes.UNSET'>`.
    """
    schema = load_cab_schema("wsclean", detail="hidden", config=library_config)
    leaked = [name for name, param in schema.inputs.items() if "UNSET" in str(param.default)]
    assert not leaked


def test_an_implicit_output_reports_the_value_it_takes(library_config: LoadedConfig):
    schema = load_cab_schema("wsclean", detail="implicit", config=library_config)
    assert schema.outputs["source-list"].implicit


def test_every_parameter_carries_a_category(library_config: LoadedConfig):
    schema = load_cab_schema("wsclean", detail="hidden", config=library_config)
    categories = {param.category for param in schema.inputs.values()}
    assert categories <= {"required", "optional", "implicit", "obscure", "hidden"}
    assert "required" in categories


# ---------------------------------------------------------------------------
# Tool-level behaviour
# ---------------------------------------------------------------------------


def test_list_cabs_reports_the_full_catalogue():
    output = list_cabs()
    assert "wsclean" in output
    assert "quartical" in output


def _block(answer: str, heading: str) -> list[str]:
    """The CSV lines under one `# <cab> <section>` heading, up to the next heading."""
    lines = answer.splitlines()
    start = next(index for index, line in enumerate(lines) if line.startswith(heading))
    block: list[str] = []
    for line in lines[start + 1 :]:
        if line.startswith("#"):
            break
        if line:
            block.append(line)
    return block


def test_cab_docs_without_params_gives_types_and_defaults_but_no_descriptions():
    answer = cab_docs(cabs=["wsclean"])
    block = _block(answer, "# wsclean inputs")
    assert block[0] == "param,dtype,required,default"
    assert any(line.startswith("niter,") for line in block)


def test_cab_docs_with_params_adds_choices_and_descriptions_for_only_those():
    answer = cab_docs(cabs=["wsclean"], params=["ms", "niter"])
    block = _block(answer, "# wsclean inputs")
    assert block[0] == "param,dtype,required,default,choices,info"
    assert sorted(line.split(",")[0] for line in block[1:]) == ["ms", "niter"]


def test_cab_docs_columns_replace_the_defaults():
    answer = cab_docs(cabs=["wsclean"], params=["ms"], columns=["dtype", "category"])
    assert _block(answer, "# wsclean inputs")[0] == "param,dtype,category"


def test_cab_docs_names_the_cab_once_per_block_not_on_every_row():
    answer = cab_docs(cabs=["wsclean"])
    assert not any(line.startswith("wsclean,") for line in answer.splitlines())


def test_cab_docs_reaches_a_nested_param_by_its_dotted_name():
    answer = cab_docs(cabs=["quartical"], params=["input_ms.path"])
    assert any(line.startswith("input_ms.path,") for line in answer.splitlines())


def test_cab_docs_answers_several_cabs_in_one_call():
    answer = cab_docs(cabs=["wsclean", "quartical"], params=["*ms*"], section="inputs")
    assert _block(answer, "# wsclean inputs")
    assert _block(answer, "# quartical inputs")


def test_cab_docs_section_outputs_leaves_the_inputs_out():
    answer = cab_docs(cabs=["wsclean"], section="outputs")
    assert "# wsclean outputs" in answer
    assert "# wsclean inputs" not in answer


def test_cab_docs_reports_an_unknown_cab_without_sinking_the_batch():
    answer = cab_docs(cabs=["no-such-cab", "wsclean"], params=["ms"])
    assert "# error: no cab 'no-such-cab'; list_cabs names the cabs installed" in answer
    assert "# wsclean inputs" in answer, answer
    assert any(line.startswith("ms,") for line in _block(answer, "# wsclean inputs"))


def test_cab_docs_says_when_a_pattern_matches_nothing():
    answer = cab_docs(cabs=["wsclean"], params=["no-such-param-*"])
    assert answer == "# wsclean: no parameter matches no-such-param-*"


def test_cab_docs_says_nothing_of_a_section_the_named_params_are_not_in():
    answer = cab_docs(cabs=["wsclean"], params=["niter"])
    assert "outputs" not in answer


def test_an_empty_catalogue_names_the_variable_that_configures_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The fix an agent is given must exist: there is no `boepie config`."""

    class _Loaded:
        skipped_sources: tuple[str, ...] = ()

    monkeypatch.setattr(cabs, "loaded_config", _Loaded)
    monkeypatch.setattr(cabs, "list_cabs_with_info", lambda config: [])

    message = cabs.list_cabs()

    assert "BOEPIE_PIPELINE_SOURCES" in message
    assert "boepie config" not in message
