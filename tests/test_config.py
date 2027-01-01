"""Schema and path-handling tests for core/config.py."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from core.config import (
    Config,
    EngineConfig,
    ExecutionConfig,
    KnowledgeConfig,
    OutputConfig,
    ProviderConfig,
)


def test_negative_numeric_config_fields_fail_fast() -> None:
    """Bad numeric settings must raise at construction, not silently run a
    broken quest: negative iteration caps and non-positive timeouts."""
    from pydantic import ValidationError
    with pytest.raises(ValidationError):
        EngineConfig(max_iterations=-1)
    with pytest.raises(ValidationError):
        EngineConfig(web_plots_timeout_s=-10)
    with pytest.raises(ValidationError):
        ProviderConfig(cli_timeout_s=0)        # gt=0 → 0 rejected
    with pytest.raises(ValidationError):
        ExecutionConfig(timeout_s=0)
    with pytest.raises(ValidationError):
        ExecutionConfig(clean_check_timeout_s=0)
    with pytest.raises(ValidationError):
        KnowledgeConfig(full_text_fetch_timeout_s=-1)
    # Sanity: the defaults still construct.
    assert EngineConfig().max_iterations == 2


def test_explicit_cli_timeout_raises_the_builtin_per_node_budgets() -> None:
    """An explicit `cli_timeout_s` is a floor, not a fallback.

    The built-in `node_cli_timeout_s` map carries entries BELOW the default
    300 s ceiling for some nodes, and the provider resolves the per-node entry
    first — so a quest asking for 900 s silently got 600 s on
    `implement_outline` and lost the work when the call was killed there.
    """
    cfg = ProviderConfig(name="codex_cli", cli_timeout_s=900.0)
    # Raised to the floor.
    assert cfg.node_cli_timeout_s["implement_outline"] == 900.0
    assert cfg.node_cli_timeout_s["web_plots"] == 900.0
    # Already at or above it — untouched.
    assert cfg.node_cli_timeout_s["implement"] == 1800.0
    assert cfg.node_cli_timeout_s["execute_reflect"] == 900.0


def test_a_user_written_per_node_map_is_honoured_verbatim() -> None:
    """Writing both numbers is deliberate: a tighter per-node budget is a
    legitimate way to catch a hang on one node faster, so the floor must not
    override a map the user supplied."""
    cfg = ProviderConfig(
        name="codex_cli",
        cli_timeout_s=900.0,
        node_cli_timeout_s={"implement_outline": 120.0},
    )
    assert cfg.node_cli_timeout_s["implement_outline"] == 120.0
    # The steps the map does not name keep their built-in budgets (raised to the floor), not the 900 s base alone.
    built_in = ProviderConfig(name="codex_cli").node_cli_timeout_s
    assert {k: v for k, v in cfg.node_cli_timeout_s.items() if k != "implement_outline"} == \
        {k: max(v, 900.0) for k, v in built_in.items() if k != "implement_outline"}


def test_default_cli_timeout_leaves_the_per_node_budgets_alone() -> None:
    """No regression for quests that never set `cli_timeout_s`: the built-in
    per-node map stays exactly as shipped."""
    cfg = ProviderConfig(name="codex_cli")
    assert cfg.cli_timeout_s == 300.0
    assert cfg.node_cli_timeout_s["implement_outline"] == 600.0
    assert cfg.node_cli_timeout_s["web_plots"] == 180.0


def test_a_lower_explicit_cli_timeout_never_lowers_a_per_node_budget() -> None:
    """The floor only ever raises. Asking for a short global ceiling must not
    shrink a reasoning-heavy node's budget behind the user's back."""
    cfg = ProviderConfig(name="codex_cli", cli_timeout_s=60.0)
    assert cfg.node_cli_timeout_s["implement_outline"] == 600.0
    assert cfg.node_cli_timeout_s["implement"] == 1800.0


def write_cfg(tmp_path: Path, body: dict) -> Path:
    p = tmp_path / "config.yaml"
    p.write_text(yaml.safe_dump(body), encoding="utf-8")
    return p


def test_retry_model_escalation_is_off_by_default() -> None:
    """FI never picks the models a quest pays for. The fallback map is what
    swaps the model on a retry, and it is sent to whichever CLI is active, so
    it must not ship pre-filled with one vendor's model name."""
    assert ProviderConfig().node_model_fallbacks == {}
    for name in ("claude_cli", "codex_cli", "gemini_cli", "copilot_cli",
                 "antigravity_cli"):
        assert ProviderConfig(name=name).node_model_fallbacks == {}, name


def test_retry_model_escalation_default_is_not_shared_between_configs() -> None:
    a = ProviderConfig(name="codex_cli")
    a.node_model_fallbacks["implement"] = "x"
    assert ProviderConfig(name="codex_cli").node_model_fallbacks == {}


def test_a_config_file_without_the_key_has_no_escalation(tmp_path: Path) -> None:
    cfg = Config.from_yaml(write_cfg(tmp_path, {
        "topic": "t", "provider": {"name": "codex_cli", "model": "gpt-5-codex"},
    }))
    assert cfg.provider.node_model_fallbacks == {}


def test_a_user_written_fallback_map_is_honoured_verbatim(tmp_path: Path) -> None:
    """Opting in is one YAML block; the user's map replaces the (empty)
    default exactly, with no built-in entry merged in."""
    cfg = Config.from_yaml(write_cfg(tmp_path, {
        "topic": "t",
        "provider": {
            "name": "codex_cli", "model": "gpt-5-codex",
            "node_model_fallbacks": {"write": "my-stronger-model"},
        },
    }))
    assert cfg.provider.node_model_fallbacks == {"write": "my-stronger-model"}


def test_knowledge_offline_defaults_off(tmp_path: Path) -> None:
    """Default: offline knobs are off / unset so normal machines keep
    fetching models from huggingface.co."""
    cfg = KnowledgeConfig()
    assert cfg.offline is False
    assert cfg.models_dir is None


def test_knowledge_offline_from_yaml(tmp_path: Path) -> None:
    """YAML can pin offline + a local models dir (with ~ expansion)."""
    cfg = KnowledgeConfig.model_validate(
        {"offline": True, "models_dir": "~/fi-models"}
    )
    assert cfg.offline is True
    assert cfg.models_dir == Path("~/fi-models").expanduser()


def test_knowledge_offline_env_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    """``FI_OFFLINE`` / ``FI_MODELS_DIR`` seed the defaults so a machine
    can be configured offline without per-quest YAML."""
    monkeypatch.setenv("FI_OFFLINE", "yes")
    monkeypatch.setenv("FI_MODELS_DIR", str(Path.home() / "m"))
    cfg = KnowledgeConfig()
    assert cfg.offline is True
    assert cfg.models_dir == (Path.home() / "m")


def test_knowledge_yaml_overrides_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Explicit ``offline: false`` in input wins over a truthy env."""
    monkeypatch.setenv("FI_OFFLINE", "1")
    cfg = KnowledgeConfig.model_validate({"offline": False})
    assert cfg.offline is False


def test_minimal_config_loads(tmp_path: Path) -> None:
    cfg = Config.from_yaml(
        write_cfg(tmp_path, {"topic": "test topic", "title": "test-title"})
    )
    assert cfg.topic == "test topic"
    assert cfg.title == "test-title"
    assert cfg.provider.name == "codex"
    assert cfg.engine.framework == "langgraph"
    assert cfg.execution.sandbox == "venv"
    assert cfg.knowledge.enabled is True
    assert cfg.output.kinds == ["paper_md", "paper_pdf"]


def test_tilde_expansion_in_output_dir(tmp_path: Path) -> None:
    cfg = Config.from_yaml(
        write_cfg(
            tmp_path,
            {
                "topic": "t",
                "output": {"output_dir": "~/some-output-dir"},
            },
        )
    )
    assert "~" not in str(cfg.output.output_dir)
    assert cfg.output.output_dir.is_absolute() or str(cfg.output.output_dir).startswith(("/", "C:", "~")) is False


def test_axon_config_inline_dict(tmp_path: Path) -> None:
    cfg = Config.from_yaml(
        write_cfg(
            tmp_path,
            {
                "topic": "t",
                "knowledge": {
                    "enabled": True,
                    "axon_config": {"embedding": {"provider": "ollama"}},
                    "top_k": 7,
                },
            },
        )
    )
    assert isinstance(cfg.knowledge.axon_config, dict)
    assert cfg.knowledge.top_k == 7


@pytest.mark.parametrize(
    "patch",
    [
        # Each entry exercises a Literal alphabet that must stay in lock-step
        # with code elsewhere in the repo (see id for the cross-reference).
        pytest.param(
            {"provider": {"name": "not-a-provider"}}, id="provider-vs-provider.py",
        ),
        pytest.param(
            {"execution": {"sandbox": "wasm"}}, id="sandbox-vs-make_executor",
        ),
        pytest.param(
            {"engine": {"framework": "autogen"}}, id="framework-vs-engine.py",
        ),
        pytest.param(
            {"output": {"paper_format": "acm"}}, id="paper_format-vs-templates",
        ),
        pytest.param(
            {"output": {"kinds": ["paper_md", "video"]}},
            id="kinds-vs-generation",
        ),
    ],
)
def test_invalid_literal_rejected(tmp_path: Path, patch: dict) -> None:
    body = {"topic": "t", **patch}
    with pytest.raises(Exception):
        Config.from_yaml(write_cfg(tmp_path, body))


def test_axon_config_path_string_expanded(tmp_path: Path) -> None:
    """When `axon_config` is a string, the validator coerces to Path and
    expands `~`. The Knowledge layer's `_build_brain` dispatches on
    `isinstance(..., Path)`, so this branch must hit Path."""
    cfg = Config.from_yaml(
        write_cfg(
            tmp_path,
            {
                "topic": "t",
                "knowledge": {"axon_config": "~/axon-config.yaml"},
            },
        )
    )
    assert isinstance(cfg.knowledge.axon_config, Path)
    assert "~" not in str(cfg.knowledge.axon_config)


def test_axon_config_path_object_expanded() -> None:
    """Direct Python construction with a `Path` containing `~` — the
    validator should still expand it (mirrors the output_dir behaviour)."""
    kc = KnowledgeConfig(axon_config=Path("~/axon.yaml"))
    assert isinstance(kc.axon_config, Path)
    assert "~" not in str(kc.axon_config)


def test_axon_config_none_default() -> None:
    """Default `axon_config` is None — no validator coercion."""
    kc = KnowledgeConfig()
    assert kc.axon_config is None
    assert kc.enabled is True
    # top_k bumped 5 → 8 when the Axon vs external caps were split:
    # dense embedding hits are precise, 8 is the new sweet spot.
    assert kc.top_k == 8
    # New independent cap on external (web) search results.
    assert kc.external_top_k == 20
    assert kc.write_back_quests is True


def test_output_config_defaults_roundtrip() -> None:
    """OutputConfig() defaults should survive a model_dump → model_validate
    round trip without changing field values."""
    oc = OutputConfig()
    dumped = oc.model_dump()
    reconstructed = OutputConfig.model_validate(dumped)
    assert reconstructed.kinds == oc.kinds == ["paper_md", "paper_pdf"]
    assert reconstructed.paper_format == oc.paper_format == "article"
    assert reconstructed.output_dir == oc.output_dir == Path("./outputs")


def test_full_config_yaml_roundtrip_stable(tmp_path: Path) -> None:
    """Round-trip through YAML → model → dump → model again should be a
    fixed point on the second pass (the first pass may add defaults)."""
    cfg1 = Config.from_yaml(
        write_cfg(
            tmp_path,
            {
                "topic": "round-trip topic",
                "title": "rt-title",
                "provider": {"name": "ollama", "model": "qwen2.5"},
                "execution": {"sandbox": "venv", "timeout_s": 900},
                "knowledge": {"top_k": 3},
                "output": {
                    "kinds": ["paper_md", "slides"],
                    "paper_format": "neurips",
                    "output_dir": "./out",
                },
            },
        )
    )
    dumped1 = cfg1.model_dump(mode="json")
    cfg2 = Config.model_validate(dumped1)
    dumped2 = cfg2.model_dump(mode="json")
    assert dumped1 == dumped2
    # Field-level cross-checks to catch silent coercion drift.
    assert cfg2.provider.name == "ollama"
    assert cfg2.execution.sandbox == "venv"
    assert cfg2.execution.timeout_s == 900
    assert cfg2.output.paper_format == "neurips"
    assert cfg2.output.kinds == ["paper_md", "slides"]
    assert cfg2.knowledge.top_k == 3


def test_top_k_rejects_zero_and_negative(tmp_path: Path) -> None:
    """`top_k` < 1 produces surprising slicing behavior in
    `Knowledge.asearch` (e.g., local-paper slice returns empty even
    though papers are pinned). Pydantic must reject these up-front."""
    from pydantic import ValidationError

    with pytest.raises(ValidationError, match="greater than or equal to 1"):
        KnowledgeConfig(top_k=0)
    with pytest.raises(ValidationError, match="greater than or equal to 1"):
        KnowledgeConfig(top_k=-3)
    # Boundary: 1 is the minimum.
    assert KnowledgeConfig(top_k=1).top_k == 1


def test_ingest_help_text_does_not_reference_knowledge_enabled(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The `--ingest` mode bypasses `KnowledgeConfig.enabled` entirely
    (it goes through a one-off Knowledge instance). Earlier the help
    text said `Requires knowledge.enabled: true in --axon-config`,
    which is wrong on two counts: --axon-config is an AxonConfig YAML
    (no `knowledge.*` namespace), and the flag bypasses that check
    anyway. Pin the corrected wording."""
    from launch import parse_args

    with pytest.raises(SystemExit):
        parse_args(["--help-all"])
    help_text = capsys.readouterr().out
    # Locate the --ingest section.
    assert "--ingest" in help_text
    assert "knowledge.enabled" not in help_text
    assert "axon" in help_text.lower()


def test_pauses_namespace_legacy_mapping_and_norway() -> None:
    """The unified `pauses:` namespace: legacy flags map in, value vocab is
    translated, and the YAML 1.1 'Norway problem' (unquoted `off` → bool
    False) is coerced back so hand-edited blocks don't need quotes."""
    from core.config import Config

    # Legacy scattered flags fold into pauses with vocab translation.
    legacy = Config.model_validate({
        "topic": "t",
        "engine": {"human_feedback_gate": "after_review", "pause_for_user_input": "after_design"},
        "knowledge": {"pause_for_user_papers": True},
    })
    assert legacy.pauses.review == "ask"
    assert legacy.pauses.supply == "before_build"
    assert legacy.pauses.papers is True

    # Unquoted `off` arrives as boolean False from YAML; coerce to "off".
    norway = Config.model_validate({
        "topic": "t", "pauses": {"review": False},
    })
    assert norway.pauses.review == "off"

    # An explicit pauses.* value always wins over a legacy flag.
    conflict = Config.model_validate({
        "topic": "t", "engine": {"human_feedback_gate": "after_review"},
        "pauses": {"review": "off"},
    })
    assert conflict.pauses.review == "off"


# --- unknown-key audit: typo'd YAML keys must fail fast (not silently drop) ---


def _write(tmp_path: Path, text: str) -> Path:
    p = tmp_path / "quest.yaml"
    p.write_text(text, encoding="utf-8")
    return p


def test_from_yaml_rejects_unknown_top_level_key(tmp_path: Path) -> None:
    p = _write(tmp_path, "topic: t\nproivder:\n  name: openai\n")  # typo: proivder
    with pytest.raises(ValueError, match="unrecognized config key"):
        Config.from_yaml(p)


def test_a_config_that_still_sets_the_retired_attempt_memory_key_loads(tmp_path: Path, caplog) -> None:
    for value in ("shadow", "off"):
        p = _write(tmp_path, f"topic: t\nengine:\n  attempt_memory: {value}\n")
        with caplog.at_level("INFO", logger="frontier_insight.config"):
            cfg = Config.from_yaml(p)
        assert cfg.topic == "t" and not hasattr(cfg.engine, "attempt_memory")
    assert "engine.attempt_memory no longer does anything" in caplog.text


def test_a_config_that_still_sets_the_removed_novelty_check_loads_and_says_it_does_nothing(tmp_path: Path, caplog) -> None:
    p = _write(tmp_path, "topic: t\nknowledge:\n  novelty_check: true\n")
    with caplog.at_level("INFO", logger="frontier_insight.config"):
        cfg = Config.from_yaml(p)
    assert cfg.topic == "t" and not hasattr(cfg.knowledge, "novelty_check")
    assert "knowledge.novelty_check no longer does anything" in caplog.text


def test_a_config_that_still_sets_the_idea_study_card_or_broaden_keys_loads_and_says_each_does_nothing(
        tmp_path: Path, caplog) -> None:
    """FI makes no research ideas, offers no study cards and never goes back to the literature: a config written for an
    earlier FI loads, and the log names each line once."""
    p = _write(tmp_path, "topic: t\nengine:\n  ideate_reflect: false\n  ideate_tournament: true\n"
                         "  evidence_gate_max_broaden: 2\npauses:\n  scope: ask\nprovider:\n  name: openai\n"
                         "  node_ensemble:\n    ideate:\n      models: [m1, m2]\n      merge: tournament\n")
    with caplog.at_level("INFO", logger="frontier_insight.config"):
        cfg = Config.from_yaml(p)
    assert cfg.topic == "t" and not cfg.provider.node_ensemble
    for gone in ("engine.ideate_reflect", "engine.ideate_tournament", "engine.evidence_gate_max_broaden", "pauses.scope"):
        section, key = gone.split(".")
        assert not hasattr(getattr(cfg, section), key), gone
        assert caplog.text.count(f"config: {gone} no longer does anything; the line can be removed.") == 1, gone
    assert "provider.node_ensemble.ideate no longer does anything" in caplog.text


def test_a_config_that_still_sets_the_searches_of_a_study_without_a_commission_loads_and_says_each_does_nothing(
        tmp_path: Path, caplog) -> None:
    """A commission gives the sources and a data study analyses the person's own files: the data search, its adapters and
    the topic-only literature search are gone. A config written for an earlier FI loads, and the log names each line once."""
    gone_keys = {
        "engine": ["auto_collect_data", "auto_collect_top_k", "dataset_adapters", "dataset_adapter_top_k"],
        "knowledge": ["relevance_guard", "relevance_min_score", "relevance_min_keep", "requery_on_low_relevance",
                      "requery_max", "literature_screen", "foundational_works"],
    }
    values = {"auto_collect_data": "true", "auto_collect_top_k": "5", "dataset_adapters": "[worldbank, wikipedia]",
              "dataset_adapter_top_k": "3", "relevance_guard": "true", "relevance_min_score": "0.2",
              "relevance_min_keep": "3", "requery_on_low_relevance": "true", "requery_max": "2",
              "literature_screen": "true", "foundational_works": "true"}
    text = "topic: t\n" + "".join(
        f"{section}:\n" + "".join(f"  {k}: {values[k]}\n" for k in keys) for section, keys in gone_keys.items())
    with caplog.at_level("INFO", logger="frontier_insight.config"):
        cfg = Config.from_yaml(_write(tmp_path, text))
    assert cfg.topic == "t"
    for section, keys in gone_keys.items():
        for key in keys:
            assert not hasattr(getattr(cfg, section), key), f"{section}.{key}"
            assert caplog.text.count(f"config: {section}.{key} no longer does anything; the line can be removed.") == 1
    # What still does something is not retired: the cross-check's search keeps using the router and the full-text fetch.
    (tmp_path / "keep").mkdir()
    keeps = _write(tmp_path / "keep", "topic: t\nknowledge:\n  source_routing: manual\n  try_fetch_full_text: false\n")
    caplog.clear()
    with caplog.at_level("INFO", logger="frontier_insight.config"):
        kept = Config.from_yaml(keeps)
    assert kept.knowledge.source_routing == "manual" and kept.knowledge.try_fetch_full_text is False
    assert "no longer does anything" not in caplog.text


def test_from_yaml_rejects_unknown_nested_key(tmp_path: Path) -> None:
    # Typos of real reliability knobs — the exact silent-revert footgun.
    p = _write(
        tmp_path,
        "topic: t\nprovider:\n  node_http_timeoutt_s: {implement: 900}\n"
        "engine:\n  reviewer_panel: []\n",
    )
    with pytest.raises(ValueError) as ei:
        Config.from_yaml(p)
    msg = str(ei.value)
    assert "provider.node_http_timeoutt_s" in msg
    assert "engine.reviewer_panel" in msg


def test_from_yaml_accepts_valid_and_legacy_keys(tmp_path: Path) -> None:
    # Real fields + a legacy pause flag (engine.human_feedback_gate → pauses.review)
    # + a free-form dict field (node_http_timeout_s values are node names).
    p = _write(
        tmp_path,
        "topic: t\ntitle: x\n"
        "provider:\n  name: openai\n  node_http_timeout_s:\n    implement: 900\n"
        "engine:\n  max_iterations: 2\n  human_feedback_gate: after_review\n"
        "knowledge:\n  enabled: false\n  pause_for_user_papers: true\n"
        "output:\n  kinds: [paper_pdf]\n",
    )
    cfg = Config.from_yaml(p)  # must not raise
    assert cfg.provider.node_http_timeout_s["implement"] == 900
    assert cfg.pauses.papers is True  # legacy flag mapped through
    assert cfg.pauses.review == "ask"


def test_the_retired_setup_question_keys_load_and_the_log_says_they_do_nothing(
        tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """The setup questions are gone: a config that still sets their keys loads, each key is said once to do nothing,
    and none of them changes the run."""
    p = _write(
        tmp_path,
        "topic: t\n"
        "engine:\n  clarify_mode: interactive\n  clarify_overrides:\n    simulatability: \"no\"\n"
        "pauses:\n  clarify: ask\n",
    )
    with caplog.at_level("INFO", logger="frontier_insight.config"):
        cfg = Config.from_yaml(p)  # must not raise
    said = sorted(r.getMessage() for r in caplog.records if "no longer does anything" in r.getMessage())
    assert said == ["config: engine.clarify_mode no longer does anything; the line can be removed.",
                    "config: engine.clarify_overrides no longer does anything; the line can be removed.",
                    "config: pauses.clarify no longer does anything; the line can be removed."], said
    assert cfg.engine.no_simulation is False and not hasattr(cfg.pauses, "clarify")


def test_the_clean_check_of_code_defaults_to_fifteen_minutes() -> None:
    assert ExecutionConfig().clean_check_timeout_s == 900


def test_code_writer_defaults_to_auto() -> None:
    # The coding agent where one can run, else the chat model (core/agent_runners.py:resolve_code_writer).
    assert EngineConfig().code_writer == "auto"
    assert EngineConfig(code_writer="chat").code_writer == "chat"


def test_code_writer_accepts_agent() -> None:
    assert EngineConfig(code_writer="agent").code_writer == "agent"


def test_code_writer_rejects_any_other_value() -> None:
    from pydantic import ValidationError

    with pytest.raises(ValidationError) as ei:
        EngineConfig(code_writer="copilot")
    msg = str(ei.value)
    assert "code_writer" in msg
    assert "'chat'" in msg and "'agent'" in msg


def test_settings_at_once_is_auto_or_a_whole_number_of_at_least_one() -> None:
    from pydantic import ValidationError
    assert ExecutionConfig().settings_at_once == "auto"
    assert ExecutionConfig(settings_at_once=4).settings_at_once == 4
    for bad in (0, -2, True, "many"):
        with pytest.raises(ValidationError):
            ExecutionConfig(settings_at_once=bad)


def test_the_two_papers_pause_keys_load_and_say_they_do_nothing(tmp_path: Path, caplog) -> None:
    """FI no longer searches by topic, so it has no paywalled papers to stop for: an older config that still sets
    ``pauses.papers`` or ``knowledge.pause_for_user_papers`` loads, and the log says each line does nothing."""
    text = "topic: t\npauses:\n  papers: true\nknowledge:\n  pause_for_user_papers: true\n"
    with caplog.at_level("INFO", logger="frontier_insight.config"):
        Config.from_yaml(_write(tmp_path, text))
    for key in ("pauses.papers", "knowledge.pause_for_user_papers"):
        assert caplog.text.count(f"config: {key} no longer does anything; the line can be removed.") == 1, key


def test_the_speed_up_call_has_the_time_of_a_call_that_returns_a_changed_simulation() -> None:
    """The speed-up's model call (node ``improve``) returns a changed simulation, like ``execute_reflect``; at the 300 s
    default it was cut off while still writing, four times over, and the study lost that time. A config that names
    other steps only keeps it."""
    assert ProviderConfig(name="claude_cli").node_cli_timeout_s["improve"] == 900.0
    named = ProviderConfig(name="claude_cli", node_cli_timeout_s={"plan": 1800.0, "implement": 1800.0})
    assert named.node_cli_timeout_s["improve"] == 900.0 and named.node_cli_timeout_s["plan"] == 1800.0


def test_the_reading_that_lists_every_claim_of_the_paper_has_the_time_of_the_other_long_readings() -> None:
    """A CLI that gives no sign of life before its answer is whole is stopped at the step's own limit, and the base 300 s was
    less than that answer takes."""
    p = ProviderConfig(name="codex_cli")
    assert p.node_cli_timeout_s["claim_check"] == p.node_cli_timeout_s["citation_check"] == 900.0
    assert p.node_http_timeout_s["claim_check"] == p.node_http_timeout_s["citation_check"] == 600.0
