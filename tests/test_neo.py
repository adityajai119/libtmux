"""Tests for libtmux.neo scope+version gated -F template builder.

These tests exercise :func:`libtmux.neo.get_output_format` and
:func:`libtmux.neo._token_scope` directly — pure-Python unit tests that
don't need a live tmux server. Scope and version classifications were
verified against tmux's ``format.c`` (see commit messages on
``parity-pt-2``).
"""

from __future__ import annotations

import itertools
import logging
import typing as t
from types import SimpleNamespace

import pytest

from libtmux import exc, neo
from libtmux.common import TMUX_MIN_VERSION
from libtmux.formats import FORMAT_SEPARATOR
from libtmux.neo import (
    _CONTEXT_ONLY_TOKENS,
    _ROW_END,
    _ROW_START,
    FIELD_VERSION,
    SCOPES_BY_LIST_CMD,
    Obj,
    _is_target_not_found_error,
    _merge_listings,
    _normalize_tmux_version,
    _split_records,
    _token_scope,
    fetch_objs,
    get_output_format,
)
from libtmux.pane import Pane

if t.TYPE_CHECKING:
    from libtmux.server import Server
    from libtmux.session import Session


class TargetNotFoundFixture(t.NamedTuple):
    """One line of tmux stderr, and whether it means "that object is gone"."""

    test_id: str
    stderr_text: str
    expected: bool


TARGET_NOT_FOUND_FIXTURES: list[TargetNotFoundFixture] = [
    TargetNotFoundFixture(
        test_id="missing-pane",
        stderr_text="can't find pane: %99",
        expected=True,
    ),
    TargetNotFoundFixture(
        test_id="missing-window",
        stderr_text="can't find window: @99",
        expected=True,
    ),
    TargetNotFoundFixture(
        test_id="missing-session",
        stderr_text="can't find session: $99",
        expected=True,
    ),
    TargetNotFoundFixture(
        test_id="daemon-not-running",
        stderr_text="no server running on /tmp/tmux-1000/default",
        expected=False,
    ),
    TargetNotFoundFixture(
        test_id="socket-missing",
        stderr_text=(
            "error connecting to /tmp/tmux-1000/nope (No such file or directory)"
        ),
        expected=False,
    ),
    TargetNotFoundFixture(
        test_id="permission-denied",
        stderr_text="error connecting to /tmp/tmux-1000/other (Permission denied)",
        expected=False,
    ),
]


@pytest.mark.parametrize(
    list(TargetNotFoundFixture._fields),
    TARGET_NOT_FOUND_FIXTURES,
    ids=[test.test_id for test in TARGET_NOT_FOUND_FIXTURES],
)
def test_is_target_not_found_error(
    test_id: str,
    stderr_text: str,
    expected: bool,
) -> None:
    """Only an unknown ``-t`` target means the object is gone.

    Every other tmux failure -- a stopped daemon, a missing socket, a
    permission error -- leaves the object's existence unknown, and must keep
    surfacing as a :exc:`~libtmux.exc.LibTmuxException`.
    """
    assert _is_target_not_found_error(stderr_text) is expected


def test_exit_tokens_are_listed_at_the_minimum_tmux() -> None:
    """``pane_dead_signal`` and ``pane_dead_time`` need no gate at the minimum.

    Both tokens registered in tmux 3.3, the release before the 3.3a minimum.
    """
    fields, _ = get_output_format("list-panes", TMUX_MIN_VERSION)

    assert "pane_dead_signal" in fields
    assert "pane_dead_time" in fields


def test_gated_tokens_are_newer_than_the_minimum_tmux() -> None:
    """Every gated format token arrived after the minimum tmux."""
    minimum = _normalize_tmux_version(
        TMUX_MIN_VERSION.rstrip("abcdefghijklmnopqrstuvwxyz")
    )

    assert all(
        _normalize_tmux_version(release) > minimum for release in FIELD_VERSION.values()
    )


def test_field_version_keys_are_obj_fields() -> None:
    """Every gated field name must exist on :class:`libtmux.neo.Obj`.

    A typo in ``FIELD_VERSION`` would silently no-op; this catches
    drift between the dataclass and the version-gate table.
    """
    from libtmux.neo import Obj

    obj_fields = set(Obj.__dataclass_fields__)
    for token in FIELD_VERSION:
        assert token in obj_fields, (
            f"{token!r} in FIELD_VERSION but not declared on Obj"
        )


# Format tokens first registered in tmux 3.7 (verified against format.c /
# tmux.1 at the 3.7 tag).
TMUX_3_7_FORMAT_TOKENS = [
    "bracket_paste_flag",
    "pane_flags",
    "pane_floating_flag",
    "pane_pb_progress",
    "pane_pb_state",
    "pane_pipe_pid",
    "pane_x",
    "pane_y",
    "pane_z",
    "pane_zoomed_flag",
    "synchronized_output_flag",
]


@pytest.mark.parametrize("token", TMUX_3_7_FORMAT_TOKENS)
def test_format_token_gated_to_3_7(token: str) -> None:
    """Tmux 3.7 pane format tokens must not leak into older -F templates.

    Each token's format-table entry first appears at the 3.7 tag, so
    emitting it on 3.6 hydrates the field with the literal ``#{...}``
    text instead of an empty value.
    """
    assert FIELD_VERSION[token] == "3.7"
    fields_old, _ = get_output_format("list-panes", "3.6")
    assert token not in fields_old
    fields_new, _ = get_output_format("list-panes", "3.7")
    assert token in fields_new


@pytest.mark.parametrize("token", ["bracket_paste_flag", "synchronized_output_flag"])
def test_unprefixed_3_7_tokens_are_pane_scope(token: str) -> None:
    """The 3.7 pane tokens without a ``pane_`` prefix need scope overrides.

    Their ``format_cb_*`` dereference ``ft->wp`` (the pane), so they
    belong in ``list-panes`` output despite the missing prefix.
    """
    assert _token_scope(token) == "pane"
    fields, _ = get_output_format("list-panes", "3.7")
    assert token in fields


def test_scopes_by_list_cmd_downward_cascade() -> None:
    """Every ``list-*`` admits universal+session+window+pane scopes.

    ``list-clients`` additionally admits ``client`` scope. This pins
    the cascade asymmetry documented at ``neo.py`` SCOPES_BY_LIST_CMD.
    """
    for cmd, scopes in SCOPES_BY_LIST_CMD.items():
        assert {"universal", "session", "window", "pane"} <= scopes, (
            f"{cmd} should admit the downward-cascade core scopes"
        )
    assert "client" in SCOPES_BY_LIST_CMD["list-clients"]
    assert "client" not in SCOPES_BY_LIST_CMD["list-sessions"]
    assert "client" not in SCOPES_BY_LIST_CMD["list-windows"]
    assert "client" not in SCOPES_BY_LIST_CMD["list-panes"]


@pytest.mark.parametrize("token", sorted(_CONTEXT_ONLY_TOKENS))
def test_context_only_token_scope(token: str) -> None:
    """Tokens registered outside ``format.c`` route to the ``context`` scope.

    ``command_list_*`` is only registered by ``cmd-list-commands.c``;
    ``search_match`` by ``window-copy.c``; ``current_file`` by ``cfg.c``.
    None resolve via ``format_defaults`` for any ``list-*``, so they
    should not land in the universal bucket where they'd be emitted
    in every ``-F`` template.
    """
    assert _token_scope(token) == "context"


@pytest.mark.parametrize("list_cmd", sorted(SCOPES_BY_LIST_CMD))
def test_context_scope_excluded_from_every_list_cmd(list_cmd: str) -> None:
    """``"context"`` is excluded from every ``SCOPES_BY_LIST_CMD`` entry.

    The exclusion is the structural guarantee that context-only tokens
    don't drift into any ``-F`` template. If a future change accidentally
    admits ``"context"`` for a list subcommand, this test catches it.
    """
    assert "context" not in SCOPES_BY_LIST_CMD[list_cmd]


@pytest.mark.parametrize("token", sorted(_CONTEXT_ONLY_TOKENS))
def test_context_tokens_absent_from_every_list_cmd_template(token: str) -> None:
    """Context-only tokens never appear in any ``list-*`` ``-F`` template."""
    for list_cmd in SCOPES_BY_LIST_CMD:
        fields, _ = get_output_format(list_cmd, "3.6a")
        assert token not in fields, (
            f"{token!r} (context-only) leaked into {list_cmd} template"
        )


def test_token_scope_unknown_for_unclassified_field() -> None:
    """``_token_scope`` returns ``"unknown"`` for any unrecognized field.

    ``"unknown"`` must be absent from every :data:`SCOPES_BY_LIST_CMD`
    entry, so a future field added without classification is silently
    excluded from every ``-F`` template rather than emitted under a list
    command where it might crash older tmux.
    """
    assert _token_scope("libtmux_test_nonexistent_token") == "unknown"
    for allowed in SCOPES_BY_LIST_CMD.values():
        assert "unknown" not in allowed


def test_every_obj_field_classifies_to_known_scope() -> None:
    """Every declared ``Obj`` field must classify to a known scope.

    Adding a new field without a matching prefix / override /
    known-token table entry would silently exclude it from every
    ``list-*`` template (via the fail-closed default). This test
    surfaces that misclassification as a deterministic failure rather
    than a runtime hydration-as-None.
    """
    unclassified: list[str] = []
    for name in Obj.__dataclass_fields__:
        if name == "server":
            continue
        if _token_scope(name) == "unknown":
            unclassified.append(name)
    assert not unclassified, (
        "Obj fields with no scope classification "
        "(add them to _SCOPE_OVERRIDES, _SCOPE_PREFIXES, "
        f"_UNIVERSAL_TOKENS, or _CONTEXT_ONLY_TOKENS): {unclassified}"
    )


class SplitRecordsFixture(t.NamedTuple):
    """Test fixture for :func:`_split_records`."""

    test_id: str
    values: list[list[str]]


SPLIT_RECORDS_FIXTURES: list[SplitRecordsFixture] = [
    SplitRecordsFixture("single_clean_record", [["a", "b", "c"]]),
    SplitRecordsFixture("two_clean_records", [["a", "b", "c"], ["d", "e", "f"]]),
    SplitRecordsFixture("newline_in_first_field", [["a\nx", "b", "c"]]),
    SplitRecordsFixture("newline_in_middle_field", [["a", "b\nx", "c"]]),
    SplitRecordsFixture("newline_in_last_field", [["a", "b", "c\nx"]]),
    SplitRecordsFixture("consecutive_newlines", [["a", "b\n\n\nx", "c"]]),
    SplitRecordsFixture(
        "poisoned_record_between_clean_ones",
        [["a", "b", "c"], ["d", "e\npath", "f"], ["g", "h", "i"]],
    ),
    SplitRecordsFixture("empty_values", [["", "", ""]]),
]


def _framed_row(values: list[str]) -> str:
    """Return a row as tmux prints it for the template ``fetch_objs`` sends."""
    fields = "".join(f"{value}{FORMAT_SEPARATOR}" for value in values)
    return f"\n{_ROW_START}{fields}{_ROW_END}"


@pytest.mark.parametrize(
    SplitRecordsFixture._fields,
    SPLIT_RECORDS_FIXTURES,
    ids=[fixture.test_id for fixture in SPLIT_RECORDS_FIXTURES],
)
def test_split_records_round_trips_newlines(
    test_id: str,
    values: list[list[str]],
) -> None:
    """A newline inside a value must not split its record.

    tmux emits one record per line, so a value containing a newline --
    ``pane_current_path`` under a directory whose name has one -- used
    to arrive as two short fragments and fail ``parse_output``'s strict
    ``zip``. Because every pane row carries ``pane_current_path``, that
    broke enumeration for the whole server, not just the one pane.
    """
    assert test_id
    field_count = len(values[0])
    listing = "".join(_framed_row(record) for record in values)

    records = _split_records(listing, field_count)

    assert records == [
        "".join(f"{value}{FORMAT_SEPARATOR}" for value in record) for record in values
    ]


def test_split_records_reports_a_forged_separator() -> None:
    """A value carrying the separator is named, not a ``zip`` message."""
    with pytest.raises(exc.LibTmuxException, match="could not be parsed"):
        _split_records(_framed_row(["a", "b", "c"]), 2)


def test_split_records_handles_no_objects() -> None:
    """An empty listing yields no records rather than a bogus one."""
    assert _split_records("", 5) == []


BLANK = -1
"""Cut a row before tmux copies even the text ahead of its first field."""

Cut: t.TypeAlias = t.Callable[[int, int], int | None]
"""Map a listing's number and a row's number to the field tmux stops at."""


class FakeTmux:
    """Stand in for ``tmux_cmd``, printing listings with rows cut short.

    Expands each ``-F`` template as tmux 3.7 and later do: text is copied, and a
    cut row stops at a ``#{`` and loses everything after it.
    """

    def __init__(self, cut: Cut, rows: int = 3) -> None:
        self.cut = cut
        self.rows = rows
        self.listings = 0
        self.commands: list[tuple[str, ...]] = []
        self.timeouts: list[float | None] = []

    def _row(self, template: str, row: int, cut: int | None) -> str:
        if cut == BLANK:
            return ""
        text, *fields = template.split("#{")
        for number, field in enumerate(fields):
            if number == cut:
                break
            name, after = field.split("}", 1)
            value = f"%{row}" if name == "pane_id" else f"{name}-{row}"
            text += value + after
        return text

    def __call__(
        self,
        *args: str,
        tmux_bin: str | None = None,
        timeout: float | None = None,
    ) -> SimpleNamespace:
        """Answer every command in *args*, which ``;`` separates."""
        self.commands.append(args)
        self.timeouts.append(timeout)
        stdout: list[str] = []
        for separates, command in itertools.groupby(args, lambda arg: arg == ";"):
            if separates:
                continue
            words = list(command)
            template = next((word[2:] for word in words if word[:2] == "-F"), None)
            if template is None:
                stdout.append(words[-1])
                continue
            stdout.extend(
                self._row(template, row, self.cut(self.listings, row))
                for row in range(self.rows)
            )
            self.listings += 1
        while stdout and stdout[-1] == "":
            stdout.pop()
        return SimpleNamespace(cmd=list(args), stdout=stdout, stderr=[], returncode=0)


class CutListingFixture(t.NamedTuple):
    """Test fixture for listings whose rows tmux cut short."""

    test_id: str
    cut: Cut
    processes: int | None
    """tmux processes needed to list every row, or ``None`` if none suffice."""


CUT_LISTING_FIXTURES: list[CutListingFixture] = [
    CutListingFixture("nothing_cut", lambda listing, row: None, 1),
    CutListingFixture(
        "row_cut_once",
        lambda listing, row: 5 if (listing, row) == (0, 1) else None,
        2,
    ),
    CutListingFixture(
        "last_row_blank_once",
        lambda listing, row: BLANK if (listing, row) == (0, 2) else None,
        2,
    ),
    CutListingFixture(
        "every_listing_cuts_another_row",
        lambda listing, row: 5 if row == listing % 3 else None,
        2,
    ),
    CutListingFixture(
        "same_row_always_cut",
        lambda listing, row: 5 if row == 1 else None,
        None,
    ),
    CutListingFixture(
        "last_row_always_blank",
        lambda listing, row: BLANK if row == 2 else None,
        None,
    ),
    CutListingFixture("every_row_cut_to_nothing", lambda listing, row: 0, None),
]


@pytest.mark.parametrize(
    CutListingFixture._fields,
    CUT_LISTING_FIXTURES,
    ids=[fixture.test_id for fixture in CUT_LISTING_FIXTURES],
)
def test_fetch_objs_never_returns_a_cut_row(
    monkeypatch: pytest.MonkeyPatch,
    server: Server,
    test_id: str,
    cut: Cut,
    processes: int | None,
) -> None:
    """A row tmux cut short is listed again, or reported, never dropped."""
    assert test_id
    tmux = FakeTmux(cut)
    monkeypatch.setattr(neo, "tmux_cmd", tmux)

    if processes is None:
        with pytest.raises(exc.LibTmuxException, match="cut list-panes rows short"):
            fetch_objs(server, "list-panes")
        return

    rows = fetch_objs(server, "list-panes")

    assert [row["pane_id"] for row in rows] == ["%0", "%1", "%2"]
    assert [row["window_id"] for row in rows] == [f"window_id-{n}" for n in range(3)]
    assert len(tmux.commands) == processes


def test_fetch_objs_rejects_cut_rows_that_add_up(
    monkeypatch: pytest.MonkeyPatch,
    server: Server,
) -> None:
    """Two cut rows holding one row's worth of values are not one object."""
    version = str(neo.get_version(tmux_bin=server.tmux_bin))
    fields, _ = get_output_format("list-panes", version)
    kept = {1: 5, 2: len(fields) - 5}
    monkeypatch.setattr(neo, "tmux_cmd", FakeTmux(lambda listing, row: kept.get(row)))

    with pytest.raises(exc.LibTmuxException, match="cut list-panes rows short"):
        fetch_objs(server, "list-panes")


def test_fetch_objs_timeout_covers_repeats(
    monkeypatch: pytest.MonkeyPatch,
    server: Server,
) -> None:
    """Repeats share the caller's timeout, and the error names it."""
    tmux = FakeTmux(lambda listing, row: 5)
    clock = itertools.count(step=0.4)
    monkeypatch.setattr(neo, "tmux_cmd", tmux)
    monkeypatch.setattr(neo, "time", SimpleNamespace(monotonic=lambda: next(clock)))

    with pytest.raises(exc.TmuxCommandTimeout) as excinfo:
        fetch_objs(server, "list-panes", timeout=1.0)

    assert tmux.timeouts == pytest.approx([1.0, 0.6, 0.2])
    assert excinfo.value.timeout == 1.0


def test_fetch_objs_repeat_names_the_callers_timeout(
    monkeypatch: pytest.MonkeyPatch,
    server: Server,
) -> None:
    """A repeat that times out reports the caller's bound, not what was left."""
    tmux = FakeTmux(lambda listing, row: 5)

    def expire_on_repeat(
        *args: str,
        tmux_bin: str | None = None,
        timeout: float = 0,
    ) -> SimpleNamespace:
        if tmux.commands:
            raise exc.TmuxCommandTimeout(args, timeout)
        return tmux(*args, tmux_bin=tmux_bin, timeout=timeout)

    monkeypatch.setattr(neo, "tmux_cmd", expire_on_repeat)

    with pytest.raises(exc.TmuxCommandTimeout) as excinfo:
        fetch_objs(server, "list-panes", timeout=30)

    assert excinfo.value.timeout == 30


def test_fetch_objs_repeat_fits_tmux_command_limit(
    monkeypatch: pytest.MonkeyPatch,
    server: Server,
) -> None:
    """A long filter lowers the number of copies instead of failing the repeat."""
    tmux = FakeTmux(lambda listing, row: 5 if listing == 0 else None)
    monkeypatch.setattr(neo, "tmux_cmd", tmux)

    fetch_objs(server, "list-panes", filter="1" * 4000)

    repeat = tmux.commands[1]
    assert repeat.count("list-panes") == 2
    assert sum(len(arg.encode()) + 1 for arg in repeat) < 16 * 1024


def test_fetch_objs_logs_a_repeated_listing(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    server: Server,
) -> None:
    """A listing that needed repeating leaves one warning."""
    monkeypatch.setattr(
        neo,
        "tmux_cmd",
        FakeTmux(lambda listing, row: 5 if listing == 0 else None),
    )

    with caplog.at_level(logging.WARNING, logger="libtmux.neo"):
        fetch_objs(server, "list-panes")

    records = [record for record in caplog.records if record.name == "libtmux.neo"]
    assert [record.levelno for record in records] == [logging.WARNING]
    assert getattr(records[0], "tmux_subcommand", None) == "list-panes"


def test_merge_listings_rejects_copies_of_different_objects() -> None:
    """Rows are only combined when every copy lists the same objects."""
    fields = ("pane_id", "pane_title")
    first, second, other = (
        f"%{number}{FORMAT_SEPARATOR}title{FORMAT_SEPARATOR}" for number in range(3)
    )

    assert _merge_listings([[first, None], [None, second]], fields) == [first, second]
    moved = [[first, None, second], [other, second, None]]
    assert _merge_listings(moved, fields) is None
    assert _merge_listings([[first, None], [None, second, other, None]], fields) is None


def test_refresh_clears_a_field_tmux_emptied(session: Session) -> None:
    """A field tmux reports as empty reads ``""`` after a refresh."""
    pane = session.active_window.active_pane
    assert pane is not None

    pane.cmd("select-pane", "-T", "titled")
    pane.refresh()
    assert pane.pane_title == "titled"

    pane.cmd("select-pane", "-T", "")
    pane.refresh()
    assert pane.pane_title == ""


def test_empty_field_is_an_empty_string(session: Session) -> None:
    """A field tmux reports as empty is ``""``; ``None`` means it was not asked."""
    window = session.active_window
    pane = window.active_pane
    assert pane is not None

    pane.set_title("titled")
    pane.set_title("")
    pane.refresh()
    assert pane.pane_title == ""

    fresh = Pane.from_pane_id(server=session.server, pane_id=str(pane.pane_id))
    assert fresh.pane_title == ""
    assert fresh.session_name == session.session_name
