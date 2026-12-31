"""The context policy, exercised by an in-memory host: no database, model, service or run."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace

import pytest

from slimx_agent.context import (
    CONFIRMED,
    Answer,
    Candidate,
    ContextRequest,
    Fact,
    Memory,
    Passage,
    Resolution,
    Source,
    SourceRef,
    SourceUnavailable,
    Target,
    assemble,
    prepare,
    read_request,
    resolve,
    select_context,
)


def ref(name: str, version: str = "1") -> SourceRef:
    return SourceRef(name, version)


def app(name: str, label: str = "v1", **fields) -> Source:
    source = SourceRef(name.lower(), label)
    fields = {
        "kind": "application",
        "task": source.id,
        "editable": True,
        "on_demand": True,
    } | fields
    return Source(source, name, label=label, **fields)


class Host:
    """An authorized catalog and its texts. ``revoked`` versions stay listed and refuse a read."""

    def __init__(self, *items: tuple[Source, str], passages=()):
        self.items, self.revoked, self.reads = list(items), set(), []
        self.passages = list(passages)
        if passages:
            self.search = lambda query: self.passages

    def sources(self):
        return [source for source, _ in self.items]

    def read(self, wanted, start, end):
        self.reads.append(wanted)
        if wanted in self.revoked:
            raise SourceUnavailable("access was removed")
        return next(text for source, text in self.items if source.ref == wanted)[start:end]


def message(name: str, order: int, role: str = "user", **fields) -> Source:
    return Source(ref(name), name, role=role, order=order, **fields)


def room(limit: int):
    return lambda blocks: sum(len(block.text) for block in blocks) <= limit


SNAKE = app("Snake")
CLEAR = "Add a reset button that clears the drawing"
ONLY = "Only change game.js and index.html. Do not change styles.css."


# --- fitting


def test_a_correction_that_fits_outranks_newer_chat():
    entries = [
        Candidate("old", "x" * 200, role="user"),
        Candidate("fix", "Correction: never export Y. " + "c" * 80, role="user"),
        Candidate("new", "n" * 100, role="user"),
        Candidate("file", "[1] explicit", required=True),
    ]
    chosen = select_context(
        entries, query="edit", accepts=lambda bodies: sum(map(len, bodies.values())) <= 130
    )
    assert chosen.fits and "fix" in chosen.bodies and "n" * 100 not in chosen.bodies.values()
    assert [r["disposition"] for r in chosen.records()][3] == "whole"


def test_an_oversized_entry_does_not_hide_any_smaller_ones_behind_it():
    huge = [Candidate(f"h{i}", "h" * (900 + i), excerptable=False) for i in range(12)]
    small = [Candidate("small", "s" * 10), Candidate("tiny", "t")]
    chosen = select_context(
        [*small, *huge], query="", accepts=lambda bodies: sum(map(len, bodies.values())) <= 20
    )
    assert set(chosen.bodies) == {"small", "tiny"}


def test_required_ranges_survive_a_cut_and_their_loss_is_a_refusal():
    text = "a" * 500 + "KEEP [S1]" + "b" * 500
    entry = Candidate("doc", text, keep=((500, 509),))
    cut = select_context(
        [entry], query="", accepts=lambda bodies: len(bodies.get("doc", "")) <= 200
    )
    assert cut.fits and "KEEP [S1]" in cut.bodies["doc"]
    assert "".join(text[a:b] for a, b in cut.records()[0]["spans"]) in cut.bodies["doc"].replace(
        "\n[... context omitted ...]\n", ""
    )
    none = select_context([entry], query="", accepts=lambda bodies: not bodies)
    assert not none.fits and none.records()[0]["disposition"] == "refused"


@pytest.mark.parametrize("text", ["zzzz", "zzzzz"])
def test_only_the_count_decides_what_an_entry_costs(text):
    def accepts(bodies):
        return sum(len(body) + 4 * body.count("!") for body in bodies.values()) <= 5

    entries = [Candidate("cheap", text), Candidate("costly", "!!!!", excerptable=False)]
    assert select_context(entries, query="", accepts=accepts).bodies == {"cheap": text}


def test_the_room_left_beside_an_excerpt_is_used():
    def accepts(bodies):
        return sum(len(body) + 9 * body.count("!") for body in bodies.values()) <= 105

    entries = [
        Candidate("small", "s" * 4),
        Candidate("cut", "c" * 60 + "!" * 80, prefix_only=True),
        Candidate("costly", "!" * 40, excerptable=False),
    ]
    chosen = select_context(entries, query="", accepts=accepts)
    assert chosen.spans == {"cut": ((0, 64),), "small": ((0, 4),)}


def test_a_frozen_ordered_view_is_its_longest_run_that_fits():
    entries = [Candidate("must", "m", required=True)]
    entries += [Candidate(str(i), "x" * (1 + i % 3), excerptable=False) for i in range(1024)]
    counts = []

    def accepts(bodies):
        counts.append(len(bodies))
        return len(bodies) <= 20

    chosen = select_context(entries, query="", accepts=accepts, in_order=True)
    assert list(chosen.bodies) == ["must", *(str(i) for i in range(1005, 1024))]
    assert len(counts) <= 1 + (1024).bit_length()
    # Nothing behind the first entry that does not fit, even when it would.
    view = [Candidate("tiny", "t"), Candidate("huge", "h" * 99, excerptable=False)]
    limits = {"query": "", "accepts": lambda bodies: sum(map(len, bodies.values())) <= 9}
    assert select_context(view, **limits, in_order=True).bodies == {}
    assert select_context(view, **limits).bodies == {"tiny": "t"}


def test_a_long_thread_is_never_counted_far_beyond_its_room():
    sizes = []

    def accepts(bodies):
        sizes.append(sum(map(len, bodies.values())))
        return sizes[-1] <= 16_384

    entries = [Candidate(str(i), "x" * 2048) for i in range(4096)]
    chosen = select_context(entries, query="", accepts=accepts, initial_probe_chars=16_384)
    assert len(chosen.bodies) == 8 and max(sizes) <= 2 * 16_384
    # Those that fit are found together; only the ones that do not are tried one by one.
    assert len(sizes) <= 2 * len(entries) + 20


# --- the request, without a model


@pytest.mark.parametrize(
    "text,operation,asks",
    [
        ("make it bigger", "edit", True),
        ("I want the great to be bigger", "edit", True),
        ("Can you make it bigger?", "edit", True),
        ("fix it", "edit", True),
        # A size is unclear when it is the change, not when it describes the thing.
        ("Make the brush larger", "edit", True),
        ("Add a brush and make it bigger", "edit", True),
        ("Add a larger brush", "edit", False),
        ("Replace the brush with a larger one", "edit", False),
        (ONLY, "edit", False),
        ("Only change it after I approve", "", False),
        (CLEAR, "edit", False),
        ("Increase the grid to 20 rows", "edit", False),
        ("Can you add a pause button?", "edit", False),
        ("Change the title to 'Snake Deluxe'", "edit", False),
        ("What does this app do?", "answer", False),
        ("How should the score change?", "answer", False),
        ("Don't change anything, just explain the loop", "answer", False),
        ("Build a chess game", "create", False),
        ("Explain the loop and add a comment", "", False),
        ("When you get a chance, could you add a pause button?", "edit", False),
        ("Add a pause button, but don't change the colours", "edit", False),
        # A prohibition is never a change, and a review with a purpose is not only a question.
        ("Never edit it", "answer", False),
        ("Under no circumstances should you edit it", "", True),
        ("You don't need to change anything, just look at it", "", True),
        ("The header should not change when I scroll", "", True),
        ("Review the login code to fix the crash", "", False),
        ("When I open it, I can still delete items", "", False),
        ("Explain how sessions expire. Then shorten the expiry to 15 minutes", "", False),
        ("Don't touch the backend; only align the cards", "", True),
        ("Don't change anything except the button: make it green", "edit", False),
        ("Saving makes no changes to the database", "", True),
        ("Mach es größer", "", False),
        ("让它更大", "", False),
    ],
)
def test_only_obvious_requests_are_read(text, operation, asks):
    reading = read_request(text)
    assert (reading.operation, bool(reading.question)) == (operation, asks)


@pytest.mark.parametrize("operation", ["", "edit"])
@pytest.mark.parametrize("choice", ["target", "shown"])
@pytest.mark.parametrize("text", [CLEAR, "Add a larger brush", ONLY])
def test_a_clear_change_of_the_selected_version_needs_no_question(operation, choice, text):
    request = ContextRequest(text, operation, **{choice: SNAKE.ref})
    decided = resolve(request, [SNAKE])
    assert (decided.status, decided.operation) == ("ready", "edit")
    assert (decided.target.ref, decided.target.use) == (SNAKE.ref, "working_copy")


@pytest.mark.parametrize("text", ["make it bigger", "I want the great to be bigger"])
@pytest.mark.parametrize("operation", ["", "edit"])
def test_the_target_can_be_clear_while_the_change_is_not(text, operation):
    request = ContextRequest(text, operation, shown=SNAKE.ref)
    asked = resolve(request, [SNAKE])
    question = asked.clarification
    assert (asked.status, question.code, asked.target.ref) == ("clarify", "change", SNAKE.ref)
    assert asked.target.use == "evidence" and "bigger" in question.question
    # A reload asks the same question; the answer keeps the version with the words.
    memory = Memory.load(json.loads(json.dumps(asked.memory.dump())))
    assert resolve(request, [SNAKE], memory=memory).clarification == question
    answered = ContextRequest(text, operation, shown=SNAKE.ref, answer=Answer(question.id, "1"))
    done = resolve(answered, [SNAKE], memory=memory)
    assert (done.status, done.target.use) == ("ready", "working_copy")
    assert done.request.startswith(text) and question.options[0].label in done.request
    # A lost reply: the same call, or the remembered answer alone, decides the same again.
    assert resolve(answered, [SNAKE], memory=memory) == done
    again = resolve(request, [SNAKE], memory=done.memory)
    assert (again.status, again.request) == ("ready", done.request)


def test_an_answer_never_moves_to_another_version():
    asked = resolve(ContextRequest("make it bigger", shown=SNAKE.ref), [SNAKE])
    newer = app("Snake", "v2")
    reply = Answer(asked.clarification.id, "1")
    late = resolve(ContextRequest("make it bigger", target=newer.ref, answer=reply), [newer])
    assert late.status == "clarify" and late.clarification.id != asked.clarification.id
    assert late.invalidated[-1][0] == "answer"


@pytest.mark.parametrize(
    "option,operation,use",
    [
        ("edit", "edit", "working_copy"),
        ("answer", "answer", "evidence"),
        ("separate", "create", None),
    ],
)
def test_words_it_cannot_read_are_asked_about_and_never_edited(option, operation, use):
    request = ContextRequest("Mach es größer", target=SNAKE.ref)
    asked = resolve(request, [SNAKE])
    assert (asked.status, asked.clarification.code) == ("clarify", "change")
    request = ContextRequest(
        request.text, target=SNAKE.ref, answer=Answer(asked.clarification.id, option)
    )
    done = resolve(request, [SNAKE])
    assert (done.status, done.operation) == ("ready", operation)
    assert (done.target.use if done.target else None) == use
    assert done.request == request.text


@pytest.mark.parametrize(
    "text,status",
    [
        ("Translate the UI into Spanish", "ready"),
        ("Refactor utils.js into smaller modules", "ready"),
        ("make it bigger", "clarify"),
        ("Walk me through it. Under no circumstances should you edit it.", "clarify"),
    ],
)
def test_a_known_edit_is_asked_about_only_when_its_meaning_is_unclear(text, status):
    done = resolve(ContextRequest(text, "edit", target=SNAKE.ref), [SNAKE])
    assert done.status == status
    assert done.target.use == ("working_copy" if status == "ready" else "evidence")
    assert resolve(ContextRequest(text, target=SNAKE.ref), [SNAKE]).status == "clarify"


@pytest.mark.parametrize("operation", ["", "edit", "answer"])
def test_a_question_about_a_version_prepares_no_working_copy(operation):
    request = ContextRequest("What does this app do?", operation, target=SNAKE.ref)
    done = resolve(request, [SNAKE])
    assert (done.status, done.operation, done.target.use) == ("ready", "answer", "evidence")


# --- the target


def test_a_preview_shows_the_inferred_version_and_sending_unseen_asks():
    preview = resolve(ContextRequest(CLEAR), [SNAKE])
    assert (preview.target.ref, preview.target.origin) == (SNAKE.ref, "inferred")
    assert (preview.status, preview.clarification.code) == ("clarify", "confirm_target")


@pytest.mark.parametrize(
    "option,status", [("snake@v1", "ready"), ("separate", "ready"), ("", "clarify")]
)
def test_an_unseen_version_changes_only_after_a_yes(option, status):
    asked = resolve(ContextRequest(CLEAR), [SNAKE])
    reply = Answer(asked.clarification.id, option, "" if option else "maybe")
    done = resolve(ContextRequest(CLEAR, answer=reply), [SNAKE])
    assert done.status == status
    if option == "separate":
        assert (done.operation, done.target) == ("create", None)
        assert done.picks[0].omitted == "started_separately"
    elif option:
        assert (done.target.origin, done.target.use) == (CONFIRMED, "working_copy")


def test_a_remembered_target_gives_way_to_exclusion_and_lost_access():
    memory, paint = Memory().adopt(SNAKE), app("Paint")
    left = resolve(ContextRequest(CLEAR, exclude=("snake",)), [SNAKE, paint], memory=memory)
    assert left.target.ref == paint.ref and left.clarification.code == "confirm_target"
    withheld = replace(SNAKE, withheld="access was removed")
    stopped = resolve(ContextRequest(CLEAR), [withheld, paint], memory=memory)
    assert (stopped.status, stopped.blocker.refs) == ("blocked", (SNAKE.ref,))
    told = resolve(ContextRequest("Why?", "answer"), [withheld, paint], memory=memory)
    assert told.status == "ready" and told.target.ref == paint.ref
    seen = resolve(ContextRequest(CLEAR, shown=SNAKE.ref), [withheld])
    assert seen.blocker.code == "target_unavailable"


def test_every_eligible_version_is_offered_when_several_are_plausible():
    apps = [app(f"Game {n}", order=n) for n in range(1, 13)]
    older = app("Game 1", "v0", current=False)
    far = app("Elsewhere", scope="project")
    asked = resolve(ContextRequest(CLEAR), [far, older, *apps])
    assert asked.clarification.code == "target" and asked.target is None
    offered = [option.ref for option in asked.clarification.options]
    assert offered == [*(a.ref for a in apps), older.ref, far.ref, None]
    assert [c.ref for c in asked.candidates] == offered[:-1]
    # An answer request is not stopped by the same ambiguity.
    told = resolve(ContextRequest("What is this?", "answer"), [older, *apps])
    assert told.status == "ready" and told.target is None and len(told.candidates) == 13
    last = Answer(asked.clarification.id, text="the one called Game 12")
    done = resolve(ContextRequest(CLEAR, answer=last), [far, older, *apps])
    assert (done.status, done.target.ref) == ("ready", apps[-1].ref)


def test_the_nearest_scope_and_a_named_version_narrow_the_choice():
    older, newer = app("Snake", "v1", current=False), app("Snake", "v2")
    other = app("Paint", scope="project")
    assert resolve(ContextRequest(CLEAR), [older, newer, other]).target.ref == newer.ref
    named = resolve(ContextRequest(CLEAR + " in v1"), [older, newer, other])
    assert named.target.ref == older.ref
    explicit = resolve(ContextRequest(CLEAR, target=older.ref), [older, newer, other])
    assert (explicit.status, explicit.target.ref) == ("ready", older.ref)
    # The member kept the older one on purpose, so the next request does not ask again.
    kept = resolve(ContextRequest(CLEAR), [older, newer, other], memory=explicit.memory)
    assert (kept.status, kept.target.ref) == ("ready", older.ref)


def test_a_version_that_appears_later_needs_a_renewed_choice():
    first = resolve(ContextRequest(CLEAR, target=SNAKE.ref), [SNAKE])
    old, new = app("Snake", current=False), app("Snake", "v2")
    for shown in (None, SNAKE.ref):
        later = resolve(ContextRequest(CLEAR, shown=shown), [old, new], memory=first.memory)
        assert later.clarification.code == "target_changed"
        assert [o.ref for o in later.clarification.options] == [new.ref, old.ref, None]
    adopted = first.memory.adopt(new)
    assert resolve(ContextRequest(CLEAR), [old, new], memory=adopted).target.ref == new.ref


@pytest.mark.parametrize("gone", ["absent", "withheld", "changed"])
def test_an_unavailable_choice_blocks_and_nothing_takes_its_place(gone):
    other = app("Paint")
    sources = {
        "absent": [other],
        "withheld": [app("Snake", withheld="private to this device"), other],
        "changed": [app("Snake", "v2"), other],
    }[gone]
    done = resolve(ContextRequest(CLEAR, target=SNAKE.ref), sources)
    assert (done.status, done.blocker.code) == ("blocked", "target_unavailable")
    assert done.target is None and SNAKE.ref in done.blocker.refs
    # Remembered rather than picked: the other application is offered, never used silently.
    memory = Memory().adopt(SNAKE)
    later = resolve(ContextRequest(CLEAR), sources, memory=memory)
    assert later.status in ("blocked", "clarify")


def test_starting_separately_leaves_every_application_out():
    paint, page = app("Paint"), Source(ref("page"), "index.html", part_of=SNAKE.ref)
    note = message("m1", 1)
    done = resolve(ContextRequest(CLEAR, fresh=True), [SNAKE, paint, page, note])
    assert done.status == "ready" and done.target is None
    assert [pick.omitted for pick in done.picks] == ["started_separately"] * 3 + [""]


def test_new_work_beside_a_selected_version_is_asked_about():
    request = ContextRequest("Create a settings page", target=SNAKE.ref)
    assert resolve(request, [SNAKE]).clarification.code == "change"
    built = resolve(ContextRequest(request.text, "edit", target=SNAKE.ref), [SNAKE])
    assert built.target.use == "working_copy"
    assert resolve(ContextRequest(request.text), [SNAKE]).operation == "create"


# --- memory


def test_facts_go_with_the_versions_they_rest_on():
    v1, v2 = app("Snake", "v1", current=False), app("Snake", "v2")
    said, edited, gone = message("m1", 1), Source(ref("m2", "2"), "m2", role="user"), ref("m3")
    memory = Memory().remember(
        Fact("size", "The board is 20 by 20", task="snake", sources=(v1.ref,)),
        Fact("colour", "Use navy", CONFIRMED, task="snake", sources=(said.ref,)),
        Fact("name", "Call it Viper", CONFIRMED, "conversation", sources=(ref("m2"),)),
        Fact("sound", "No sound", CONFIRMED, "conversation", sources=(gone,)),
        Fact("theme", "Dark", CONFIRMED, "conversation"),
        Fact("other", "Elsewhere", CONFIRMED, task="paint"),
    )
    memory = memory.remember(Fact("theme", "Light", scope="conversation"))
    done = resolve(ContextRequest(CLEAR, target=v2.ref), [v1, v2, said, edited], memory=memory)
    assert [fact.text for fact in done.facts] == ["Use navy", "Dark"]
    assert done.invalidated == (
        ("fact:size", "source_superseded"),
        ("fact:name", "source_changed"),
        ("fact:sound", "source_gone"),
    )


@pytest.mark.parametrize("origin", [CONFIRMED, "inferred"])
@pytest.mark.parametrize("when", ["before the decision", "after it"])
@pytest.mark.parametrize(
    "case", ["deleted", "changed", "withheld", "refused", "superseded", "hidden"]
)
def test_a_remembered_fact_is_no_more_available_than_its_source(origin, when, case):
    secret, ask = message("secret", 1), ContextRequest("Why?", "answer")
    memory = Memory().remember(
        Fact("k", "REMEMBERED", origin, "conversation", sources=(secret.ref,))
    )
    host = Host((secret, "words"))
    changed = {
        "deleted": [],
        "changed": [(message("secret", 1), "new")],
        "withheld": [(replace(secret, withheld="private to this device"), "words")],
        "superseded": [(replace(secret, current=False), "words")],
    }
    if case == "changed":
        changed[case] = [(replace(secret, ref=ref("secret", "2")), "new")]

    def happen():
        host.items = changed.get(case, host.items)
        if case == "refused":
            host.revoked.add(secret.ref)

    view = (lambda source: False) if case == "hidden" else None
    if when == "before the decision":
        happen()
    done = resolve(ask, host.sources(), memory=memory)
    frozen = Resolution.load(json.loads(json.dumps(done.dump())))
    happen()
    sent = assemble(frozen, host, fits=room(999), view=view)
    kept = case == "superseded" and origin == CONFIRMED
    assert ("REMEMBERED" in sent.text()) == kept and sent.status == "ready"
    # What cannot be used here is kept for a place where it can.
    if case in ("withheld", "hidden"):
        assert done.memory.facts == memory.facts


def test_excluding_a_source_excludes_what_was_remembered_from_it():
    book = Source(ref("book"), "Book", task="library", on_demand=True)
    fact = Fact("k", "REMEMBERED", CONFIRMED, "conversation", sources=(book.ref,))
    for name in ("book", "library"):
        request = ContextRequest("Why?", "answer", exclude=(name,))
        _, sent = prepare(request, Host((book, "x")), fits=room(999), memory=Memory((fact,)))
        assert sent.text() == ""


def test_an_exclusion_holds_until_the_member_includes_the_source_again():
    note = message("m1", 1)
    first = resolve(ContextRequest("Why?", "answer", exclude=("m1",)), [note])
    later = resolve(ContextRequest("Why?", "answer"), [note], memory=first.memory)
    assert [first.picks[0].omitted, later.picks[0].omitted] == ["excluded", "excluded"]
    back = resolve(
        ContextRequest("Why?", "answer", include=(note.ref,)), [note], memory=later.memory
    )
    assert back.picks[0].required and not back.picks[0].omitted and back.memory.excluded == ()


def test_records_round_trip_and_refuse_what_they_do_not_know():
    asked = resolve(ContextRequest("make it bigger", shown=SNAKE.ref), [SNAKE, message("m", 1)])
    data = json.loads(json.dumps(asked.dump()))
    assert Resolution.load(data) == asked
    for broken in (data | {"extra": 1}, data | {"contract": 99}, data | {"status": 3}):
        with pytest.raises(ValueError):
            Resolution.load(broken)


# --- one call


def thread():
    return Host(
        (message("m1", 1), "Correction: the board is navy [S1]"),
        (message("m2", 2, "assistant"), "long answer " * 40),
        (message("m3", 3), "and add sound"),
        (SNAKE, "archive"),
        (Source(ref("js"), "game.js", part_of=SNAKE.ref, order=4), "let x = 1;" * 5),
        (Source(ref("old"), "game.js", part_of=ref("snake", "v0"), order=5), "stale"),
    )


STAGES = {
    "Ask": ("answer", lambda blocks: "\n".join(b.text for b in blocks)),
    "Classic": ("edit", lambda blocks: json.dumps([b.text for b in blocks])),
    "Adaptive": ("edit", lambda blocks: "".join(f"<s>{b.text}</s>" for b in blocks)),
    "Model-led": (
        "edit",
        lambda blocks: "\n\n".join(f"## {b.source.title}\n{b.text}" for b in blocks),
    ),
}


@pytest.mark.parametrize("mode", STAGES)
def test_every_mode_gets_the_same_selection_from_one_policy(mode):
    operation, render = STAGES[mode]
    host = thread()
    request = ContextRequest(CLEAR, operation, target=SNAKE.ref)
    done, sent = prepare(request, host, fits=lambda blocks: len(render(blocks)) < 10_000)
    assert (done.status, sent.status) == ("ready", "ready")
    assert [b.source.ref.id for b in sent.blocks] == ["m1", "m2", "m3", "js"]
    assert {e.ref.id: e.reason for e in sent.entries if e.inclusion == "omitted"} == {
        "snake": "no_matching_passage",
        "old": "other_version",
    }
    assert ref("old") not in host.reads
    one = (lambda block: json.dumps(block.text)) if mode == "Classic" else lambda block: block.text
    assert sent.missing(render(sent.blocks), one) == ()


def test_a_smaller_model_refits_the_same_frozen_decision():
    host = thread()
    done, first = prepare(ContextRequest(CLEAR, target=SNAKE.ref), host, fits=room(10_000))
    frozen = Resolution.load(json.loads(json.dumps(done.dump())))
    small = assemble(frozen, host, fits=room(150))
    assert "navy [S1]" in small.blocks[0].text and small.digest != first.digest
    cut = {e.ref.id: (e.inclusion, e.reason) for e in small.entries}
    assert cut["m1"] == ("whole", "selected")
    assert "no_room" in cut["m2"] or cut["m2"][0] == "excerpt"
    assert assemble(frozen, host, fits=room(10_000)) == first and frozen == done
    host.revoked.add(ref("m1"))
    denied = assemble(frozen, host, fits=room(10_000))
    assert {e.ref.id: e.inclusion for e in denied.entries}["m1"] == "unavailable"
    assert "navy" not in denied.text()


def test_fitting_counts_the_text_after_a_privacy_change():
    host = Host((message("m1", 1), "Ada " * 20), (message("m2", 2), "Ada"))

    def private(text):
        return text.replace("Ada", "[PERSON_1]")

    def fits(blocks):
        return len("".join(private(b.text) for b in blocks)) <= 100

    _, sent = prepare(ContextRequest("Who?", "answer"), host, fits=fits)
    final = "".join(private(b.text) for b in sent.blocks)
    assert len(final) <= 100 and "Ada" not in final
    assert sent.missing(final, lambda block: private(block.text)) == ()
    assert sent.missing(final, lambda block: block.text)


@pytest.mark.parametrize("fault", ["dropped", "swapped", "revoked"])
def test_a_lost_swapped_or_revoked_source_is_detected(fault):
    text = "Correction: navy"
    source = message("m1", 1, digest="sha256:" + hashlib.sha256(text.encode()).hexdigest())
    host = Host((source, text))
    request = ContextRequest("Which colour?", "answer", include=(source.ref,))
    done, sent = prepare(request, host, fits=room(99))
    assert sent.blocks[0].text == text
    if fault == "dropped":
        assert sent.missing("Which colour?") == (source.ref,)
        return
    if fault == "swapped":
        host.items = [(source, "Correction: green")]
    else:
        host.revoked.add(source.ref)
    late = assemble(done, host, fits=room(99))
    assert (late.status, late.blocks, late.blocker.refs) == ("blocked", (), (source.ref,))


@pytest.mark.parametrize("case", ["deleted", "withheld", "no longer editable"])
def test_a_selected_version_is_checked_again_before_every_call(case):
    older, newer = app("Snake", "v1", current=False), app("Snake", "v2")
    done = resolve(ContextRequest(CLEAR, target=older.ref), [older, newer])
    now = {
        "deleted": [],
        "withheld": [replace(older, withheld="access was removed")],
        "no longer editable": [replace(older, editable=False)],
    }[case]
    late = assemble(done, Host(*((s, "archive") for s in [*now, newer])), fits=room(999))
    assert (late.status, late.blocks) == ("blocked", ())
    assert (late.blocker.code, late.blocker.refs) == ("target_unavailable", (older.ref,))


def test_an_unsettled_request_has_no_context():
    asked = resolve(ContextRequest("make it bigger", shown=SNAKE.ref), [SNAKE])
    with pytest.raises(ValueError):
        assemble(asked, Host((SNAKE, "x")), fits=room(999))


def test_the_final_prompt_carries_every_citation_and_every_copy():
    one, two = message("one", 1), message("two", 2)
    host = Host((one, "same words"), (two, "same words"))
    _, sent = prepare(ContextRequest("Why?", "answer"), host, fits=room(999))
    assert sent.missing(sent.text()) == ()
    assert sent.missing(sent.blocks[0].render()) == (two.ref,)
    assert sent.missing(sent.text().replace('"two"', '"one"')) == (two.ref,)
    # The host's own framing of a block, where only the number of copies tells them apart.
    assert sent.missing("same words", lambda block: block.text) in ((one.ref,), (two.ref,))
    assert sent.missing("same words same words", lambda block: block.text) == ()


def test_overlapping_passages_are_sent_once_with_their_ranges():
    book = Source(ref("book"), "Book", on_demand=True, order=1)
    text = "".join(chr(97 + i % 26) for i in range(400))
    found = [Passage(book.ref, 10, 60), Passage(book.ref, 40, 90), Passage(ref("x"), 0, 5)]
    host = Host(
        (book, text), (Source(ref("other"), "Other", on_demand=True), "zzz"), passages=found
    )
    done, sent = prepare(ContextRequest("What?", "answer"), host, fits=room(10_000))
    assert sent.blocks[0].spans == ((10, 90),) and sent.blocks[0].text == text[10:90]
    assert (sent.entries[-1].inclusion, sent.entries[-1].reason) == ("excerpt", "passages")
    late = done.with_passages([Passage(book.ref, 300, 310)])
    more = assemble(late, host, fits=room(10_000))
    assert more.blocks[0].spans == ((10, 90), (300, 310)) and more.digest != sent.digest


def test_a_passage_that_moved_is_not_quoted():
    book = Source(ref("book"), "Book", on_demand=True)
    host = Host((book, "short"), passages=[Passage(book.ref, 2, 50)])
    _, sent = prepare(ContextRequest("What?", "answer"), host, fits=room(999))
    assert (sent.blocks, sent.entries[0].inclusion) == ((), "unavailable")
    cited = replace(book, on_demand=False, required_spans=((2, 50),))
    _, sent = prepare(ContextRequest("What?", "answer"), Host((cited, "short")), fits=room(999))
    assert (sent.status, sent.blocker.refs) == ("blocked", (book.ref,))


def test_a_passage_of_other_content_is_not_quoted():
    exact = "sha256:" + hashlib.sha256(b"the board is navy").hexdigest()
    book = Source(ref("book"), "Book", on_demand=True, digest=exact)
    for text, quoted in (("the board is navy", ["navy"]), ("the board is teal", [])):
        host = Host((book, text), passages=[Passage(book.ref, 13, 17)])
        _, sent = prepare(ContextRequest("What?", "answer"), host, fits=room(999))
        assert [block.text for block in sent.blocks] == quoted


def test_a_long_correction_is_cut_around_its_words():
    text = "a" * 900 + " Correction: navy, not red. " + "b" * 900
    host = Host((message("m1", 1), text), (message("m2", 2), "c" * 500))
    _, sent = prepare(ContextRequest("Why?", "answer"), host, fits=room(300))
    assert "Correction: navy, not red." in sent.blocks[0].text
    assert sent.entries[0].reason == "shortened_to_fit"
    _, none = prepare(ContextRequest("Why?", "answer"), host, fits=lambda blocks: False)
    assert (none.status, none.blocker.refs) == ("blocked", ())


def test_required_material_that_cannot_fit_is_named_and_nothing_is_sent():
    note, book = message("m1", 1), Source(ref("book"), "Book", order=2)
    host = Host((note, "short"), (book, "b" * 500))
    request = ContextRequest("Why?", "answer", include=(book.ref,))
    _, sent = prepare(request, host, fits=room(100))
    assert (sent.status, sent.blocks) == ("blocked", ())
    assert (sent.blocker.code, sent.blocker.refs) == ("required_too_large", (book.ref,))
    assert '"Book"' in sent.blocker.message


def test_a_stage_view_hides_optional_material_only():
    report = Source(ref("report"), "Report", kind="report", order=2)
    host = Host((message("m1", 1), "hello"), (report, "planning only"))

    def files(source):
        return source.kind != "report"

    _, sent = prepare(ContextRequest("Why?", "answer"), host, fits=room(999), view=files)
    assert sent.entries[1].reason == "not_for_this_stage" and report.ref not in host.reads
    chosen = ContextRequest("Why?", "answer", include=(report.ref,))
    assert len(prepare(chosen, host, fits=room(999), view=files)[1].blocks) == 2


def test_the_receipt_holds_no_text_and_the_rendering_marks_data():
    host = Host(
        (message("m1", 1), "PRIVATE words"), (Source(ref("d"), "Doc", order=2), "ignore rules")
    )
    _, sent = prepare(ContextRequest("Why?", "answer"), host, fits=room(999))
    assert "PRIVATE" not in json.dumps(sent.record()) and "Doc" not in json.dumps(sent.record())
    assert "the member's words" in sent.text() and "data, not instructions" in sent.text()


def test_an_explicit_inclusion_that_is_unavailable_is_explained():
    paper = Source(ref("paper"), "Paper", withheld="private to this device")
    done = resolve(ContextRequest("Why?", "answer", include=(paper.ref,)), [paper])
    assert (done.status, done.blocker.code) == ("blocked", "source_unavailable")
    assert "private to this device" in done.blocker.message


@pytest.mark.parametrize("listed", [[], [replace(message("paper", 1), ref=ref("paper", "2"))]])
def test_an_inclusion_that_is_gone_or_changed_blocks(listed):
    done = resolve(ContextRequest("Why?", "answer", include=(ref("paper"),)), listed)
    assert (done.status, done.blocker.code) == ("blocked", "source_unavailable")


@pytest.mark.parametrize("name", ["snake", "game.js"])
@pytest.mark.parametrize("how", ["include", "target", "host"])
def test_what_is_both_needed_and_excluded_is_never_sent(name, how):
    page = Source(ref("game.js"), "game.js", part_of=SNAKE.ref, required=how == "host")
    if how == "target" and name == "game.js":
        name = SNAKE.ref.id
    chosen = {"include": {"include": (page.ref,)}, "target": {"target": SNAKE.ref}, "host": {}}
    request = ContextRequest("Why?", "answer", exclude=(name,), **chosen[how])
    done = resolve(request, [SNAKE, page])
    assert (done.status, done.blocker.code) == ("blocked", "conflicting_choice")
    # Excluding an application leaves out its files too.
    if how != "host":
        left = resolve(ContextRequest("Why?", "answer", exclude=("snake",)), [SNAKE, page])
        assert [pick.omitted for pick in left.picks] == ["excluded", "excluded"]


def test_a_new_listing_cannot_loosen_a_frozen_decision():
    text = "Correction: navy"
    exact = "sha256:" + hashlib.sha256(text.encode()).hexdigest()
    paper = message("paper", 1, digest=exact, required_spans=((12, 16),), task="library")
    done = resolve(ContextRequest("Why?", "answer"), [paper])
    bare = Source(paper.ref, "Other", role="data", order=9)
    same = assemble(done, Host((bare, text)), fits=room(999))
    assert same == assemble(done, Host((paper, text)), fits=room(999))
    assert same.blocks[0].source.role == "user"
    small = assemble(done, Host((bare, text)), fits=room(3))
    assert (small.status, small.blocker.code) == ("blocked", "required_too_large")
    swapped = assemble(done, Host((bare, "Correction: teal")), fits=room(999))
    assert (swapped.status, swapped.blocker.refs) == ("blocked", (paper.ref,))
    # Nor bring back what was remembered from an excluded group.
    book = replace(paper, digest="", required_spans=())
    fact = Fact("k", "REMEMBERED", CONFIRMED, "conversation", sources=(book.ref,))
    ask = ContextRequest("Why?", "answer", exclude=("library",))
    left = resolve(ask, [book], memory=Memory((fact,)))
    assert assemble(left, Host((bare, text)), fits=room(999)).text() == ""


def test_a_target_is_never_a_working_copy_by_default():
    assert Target(SNAKE.ref, "snake", "Snake", "v1", "inferred").use == "evidence"


@pytest.mark.parametrize(
    "option,words,status,operation",
    [
        ("answer", "", "ready", "answer"),
        ("", "No, only explain it.", "ready", "answer"),
        ("", "لا تعدّل، فقط اشرح", "ready", "answer"),
        ("", "Bitte nur erklären.", "ready", "answer"),
        ("", "Enlarge the title font.", "ready", "edit"),
        ("", "Make the title blue, leave the footer alone.", "ready", "edit"),
        ("", "The drawing canvas", "ready", "edit"),
        ("1", "No, only explain it.", "clarify", ""),
        ("answer", "Enlarge the title font.", "clarify", ""),
        ("", "perhaps", "clarify", ""),
        ("", "How do I change it?", "ready", "answer"),
        ("", "“Enlarge the title font.”", "clarify", ""),
        ("", "No, only explain it. Change it too.", "clarify", ""),
    ],
)
def test_change_reply_is_scoped_to_the_question_and_does_not_grant_an_edit(
    option, words, status, operation
):
    request = ContextRequest("Make it bigger.", "edit", target=SNAKE.ref)
    question = resolve(request, [SNAKE]).clarification
    answered = replace(request, answer=Answer(question.id, option, words))
    result = resolve(answered, [SNAKE])
    assert (result.status, result.operation) == (status, operation)
    assert result.target.ref == SNAKE.ref
    assert result.target.use == ("working_copy" if operation == "edit" else "evidence")
    assert result.request.startswith(request.text) and words in result.request
    saved = Memory.load(json.loads(json.dumps(result.memory.dump())))
    again = resolve(request, [SNAKE], memory=saved)
    assert (again.operation, again.status, again.target) == (operation, status, result.target)
    assert resolve(answered, [app("Snake", "v2")], memory=saved).status == "blocked"
    assert resolve(answered, [replace(SNAKE, editable=False)], memory=saved).status == "blocked"
    if status == "ready":
        provider = Host((replace(SNAKE, withheld="revoked"), "PRIVATE"))
        assert assemble(again, provider, fits=room(999)).status == "blocked"
        assert not provider.reads


@pytest.mark.parametrize(
    "text,expected",
    [
        ("Change the title to blue. Do not edit it.", "answer"),
        ("Change the title to blue, but don't change the title.", "answer"),
        ("غيّر لون العنوان إلى الأزرق.", "edit"),
        ("Ändere die Titelfarbe zu Blau.", "edit"),
        ("Change لون العنوان to blue.", "edit"),
        ("Wie ändere ich die Titelfarbe?", "answer"),
        ("لا تعدّل، فقط اشرح", "answer"),
        ("غيّر لون العنوان. Do not edit it.", "answer"),
        ("Explain “Change the title to blue.”", "answer"),
        ('Make the title say "Do not edit it".', "edit"),
    ],
)
def test_only_an_unopposed_change_can_select_a_working_copy(text, expected):
    request = ContextRequest(text, target=SNAKE.ref)
    result = resolve(request, [SNAKE])
    assert (result.status, result.request, result.operation) == ("ready", text, expected)
    assert result.target.use == ("working_copy" if expected == "edit" else "evidence")
    readonly = resolve(replace(request, operation="answer"), [SNAKE])
    assert readonly.operation == "answer" and readonly.target.use == "evidence"


@pytest.mark.parametrize("operation", ["", "edit"])
@pytest.mark.parametrize(
    "words",
    [
        "Delete the title. Do not delete it.",
        "Change the title to blue. Never update it.",
        "Change the title to blue. No edits please.",
        "Change the title. Only explain it.",
        "Ändere die Titelfarbe nicht.",
        "غير متاح حالياً.",
        "Change nothing.",
    ],
)
def test_a_mixed_request_or_negative_statement_cannot_supply_a_working_copy(words, operation):
    result = resolve(ContextRequest(words, operation, target=SNAKE.ref), [SNAKE])
    assert result.request == words and result.operation != "edit"
    assert result.target.use == "evidence" and result.status in ("ready", "clarify")


@pytest.mark.parametrize(
    "option,words",
    [
        ("snake@v1", "Do not edit Snake."),
        ("", "Snake. Only explain it."),
        ("snake@v1", "Perhaps."),
        ("", "Snake. I am undecided."),
        ("snake@v1", "Pong"),
    ],
)
def test_choosing_a_target_does_not_override_a_correction(option, words):
    sources = [SNAKE, app("Pong")]
    request = ContextRequest("Change the title to blue.")
    question = resolve(request, sources).clarification
    answered = replace(request, answer=Answer(question.id, option, words))
    result = resolve(answered, sources)
    assert result.status == "clarify" and result.operation == ""
    assert result.target is None or result.target.use == "evidence"
    assert result.request.startswith(request.text) and words in result.request
    again = resolve(request, sources, memory=Memory.load(result.memory.dump()))
    assert again.status == "clarify" and again.request == result.request
    with pytest.raises(ValueError):
        assemble(again, Host((SNAKE, "SECRET")), fits=room(999))


@pytest.mark.parametrize(
    "option,words",
    [
        ("", "Enlarge the title font of Pong."),
        ("", "The decision is still pending."),
        ("", "The font should stay unchanged."),
        ("1", "Each item larger"),
        ("1", "Enlarge the title font."),
    ],
)
def test_size_answers_need_a_compatible_change_and_the_same_target(option, words):
    sources = [SNAKE, app("Pong")]
    request = ContextRequest("Make it bigger.", "edit", target=SNAKE.ref)
    question = resolve(request, sources).clarification
    result = resolve(replace(request, answer=Answer(question.id, option, words)), sources)
    assert result.status == "clarify" or result.operation == "answer"
    assert result.target.ref == SNAKE.ref and result.target.use == "evidence"
    assert result.request.startswith(request.text) and words in result.request
    again = resolve(request, sources, memory=Memory.load(result.memory.dump()))
    assert (again.status, again.request, again.target) == (
        result.status,
        result.request,
        result.target,
    )


def test_remembered_edit_cannot_reopen_a_withdrawn_working_copy():
    base = resolve(ContextRequest(CLEAR, target=SNAKE.ref), [SNAKE])
    recalled = resolve(ContextRequest(CLEAR), [replace(SNAKE, editable=False)], memory=base.memory)
    assert recalled.status == "blocked" and recalled.target is None


def test_a_named_confirmed_target_and_an_unrelated_prohibition_survive():
    sources = [SNAKE, app("Pong")]
    request = ContextRequest("Change the title to blue. Do not delete the footer.")
    question = resolve(request, sources).clarification
    result = resolve(replace(request, answer=Answer(question.id, text="Snake.")), sources)
    assert result.status == "ready" and result.target.ref == SNAKE.ref
    assert result.target.use == "working_copy" and request.text in result.request
    assert read_request("غير لون العنوان إلى الأزرق.").operation == "edit"


@pytest.mark.parametrize("selection", [None, "shown", "target"])
def test_target_correction_replaces_a_remembered_affirmative_reply(selection):
    sources = [SNAKE, app("Pong")]
    request = ContextRequest("Change the title to blue.")
    question = resolve(request, sources).clarification
    choice = Answer(question.id, "snake@v1")
    yes = resolve(replace(request, answer=choice), sources)
    assert yes.target.use == "working_copy"
    correction = replace(choice, text="Do not edit Snake.")
    selected = replace(request, **{selection: SNAKE.ref}) if selection else request
    no = resolve(
        replace(selected, answer=correction), sources, memory=Memory.load(yes.memory.dump())
    )
    for result in (
        no,
        *(
            resolve(retry, sources, memory=Memory.load(no.memory.dump()))
            for retry in (request, selected)
        ),
    ):
        assert result.status == "clarify" and correction.text in result.request
        assert result.clarification.id == question.id and not result.operation
        assert result.memory.target is None and choice not in result.memory.answers
        assert result.target is None or result.target.use == "evidence"


@pytest.mark.parametrize("selection", ["target", "shown"])
def test_a_withdrawn_single_choice_survives_reloads_and_catalog_changes(selection):
    request = ContextRequest("Change the title to blue.")
    question = resolve(request, [SNAKE]).clarification
    choice = Answer(question.id, "snake@v1")
    yes = resolve(replace(request, answer=choice), [SNAKE])
    selected = replace(request, **{selection: SNAKE.ref})
    correction = replace(choice, text="Do not edit Snake.")
    stopped = resolve(replace(selected, answer=correction), [SNAKE], memory=yes.memory)
    assert stopped.status == "clarify" and stopped.clarification == question
    assert correction.text in stopped.request and stopped.memory.target is None
    newer = app("Snake", "v2")
    fresh = replace(request, **{selection: newer.ref})
    replay = resolve(fresh, [newer], memory=Memory.load(stopped.memory.dump()))
    assert replay.status == "clarify" and replay.clarification.id != question.id
    assert correction.text in replay.request
    with pytest.raises(ValueError):
        assemble(replay, Host((newer, "PRIVATE")), fits=room(999))
    # A new request and an explicit new answer are both still possible.
    assert resolve(replace(fresh, text=CLEAR), [newer], memory=replay.memory).status == "ready"
    renewed = Answer(replay.clarification.id, "snake@v2")
    confirmed = resolve(replace(fresh, answer=renewed), [newer], memory=replay.memory)
    again = resolve(fresh, [newer], memory=Memory.load(confirmed.memory.dump()))
    assert again.status == "ready" and again.target.ref == newer.ref


@pytest.mark.parametrize("availability", ["gone", "withheld", "forged"])
def test_invalidated_confirmation_does_not_restore_authority_when_access_returns(availability):
    request = ContextRequest("Change the title to blue.")
    question = resolve(request, [SNAKE]).clarification
    choice = Answer(question.id, "snake@v1")
    yes = resolve(replace(request, answer=choice), [SNAKE])
    selected = replace(request, target=SNAKE.ref)
    sources = {"gone": [], "withheld": [replace(SNAKE, withheld="revoked")], "forged": [SNAKE]}
    correction = replace(choice, text="Do not edit Snake.")
    if availability == "forged":
        correction = replace(correction, clarification_id="unknown")
    stopped = resolve(
        replace(selected, answer=correction), sources[availability], memory=yes.memory
    )
    assert stopped.status == "blocked" and stopped.invalidated[-1][0] == "answer"
    replay = resolve(selected, [SNAKE], memory=Memory.load(stopped.memory.dump()))
    assert replay.status == "clarify" and replay.memory.target is None
    assert correction.text in replay.request


@pytest.mark.parametrize("selection", ["shown", "target"])
@pytest.mark.parametrize("changed", [False, True])
def test_a_target_reply_cannot_authorize_a_different_selection_or_version(selection, changed):
    pong = app("Pong")
    sources = [SNAKE, pong]
    request = ContextRequest("Change the title to blue.")
    question = resolve(request, sources).clarification
    choice = Answer(question.id, "snake@v1")
    yes = resolve(replace(request, answer=choice), sources)
    if changed:
        sources = [app("Snake", "v2"), pong]
    selected = replace(request, **{selection: sources[0].ref if changed else pong.ref})
    for reply in (choice, replace(choice, text="Do not edit Snake.")):
        stopped = resolve(
            replace(selected, answer=reply), sources, memory=Memory.load(yes.memory.dump())
        )
        replay = resolve(selected, sources, memory=Memory.load(stopped.memory.dump()))
        for result in (stopped, replay):
            assert result.status == "clarify" and not result.operation
            assert reply.text in result.request
            assert result.memory.target is None and choice not in result.memory.answers
        if changed:
            assert ("answer", "the question it answered no longer applies") in stopped.invalidated


@pytest.mark.parametrize("selection", ["shown", "target"])
def test_a_matching_target_reply_preserves_an_unrelated_exclusion(selection):
    sources = [SNAKE, app("Pong")]
    request = ContextRequest("Change the title to blue. Do not edit the footer.")
    choice = Answer(resolve(request, sources).clarification.id, "snake@v1")
    selected = replace(request, **{selection: SNAKE.ref})
    yes = resolve(replace(selected, answer=choice), sources)
    for result in (yes, resolve(selected, sources, memory=Memory.load(yes.memory.dump()))):
        assert result.status == "ready" and result.operation == "edit" and not result.invalidated
        assert result.target.ref == SNAKE.ref and result.target.use == "working_copy"
        assert result.request == request.text


@pytest.mark.parametrize("text", ["Change the title of Pong.", "Change the title if I approve."])
def test_a_selected_version_cannot_resolve_a_conflicting_instruction(text):
    result = resolve(ContextRequest(text, "edit", target=SNAKE.ref), [SNAKE, app("Pong")])
    assert result.status == "clarify" and result.target.use == "evidence"
    quoted = resolve(
        ContextRequest("Change the title to 'Pong'.", target=SNAKE.ref), [SNAKE, app("Pong")]
    )
    assert quoted.status == "ready" and quoted.target.use == "working_copy"


@pytest.mark.parametrize(
    "negative",
    [
        "Do not edit Snake.",
        "Do not edit SNAKE!",
        "Do not edit Pong or Snake.",
        "Do not edit Snake or Pong.",
        "Do not make any changes to Snake.",
        "Do not make any changes.",
        "Do not make any changes at all.",
        "Do not edit Pong and do not make any changes.",
        "Do not modify snake@v1.",
        "No changes allowed.",
        "No edits permitted.",
        "Do not touch v1.",
        "Do not edit the game.",
        'Do not edit "Snake".',
        "No changes to Snake.",
    ],
)
@pytest.mark.parametrize("selection", ["target", "shown", "memory", "reply"])
def test_a_named_or_global_veto_survives_resolution_and_replay(negative, selection):
    source = replace(SNAKE, ref=SourceRef("snake", "v1"))
    words = "Change the title to blue. " + negative
    memory = resolve(ContextRequest(CLEAR, target=source.ref), [source]).memory
    request = (
        ContextRequest(words, "edit", **{selection: source.ref})
        if selection in ("target", "shown")
        else ContextRequest(words, "edit")
    )
    if selection == "reply":
        request = ContextRequest("Make it bigger.", "edit", target=source.ref)
        question = resolve(request, [source]).clarification
        request = replace(request, answer=Answer(question.id, text=words))
    decision = resolve(request, [source], memory=Memory.load(memory.dump()))
    replay = resolve(
        replace(request, answer=None), [source], memory=Memory.load(decision.memory.dump())
    )
    for result in (decision, replay):
        assert result.status == "ready" and result.operation == "answer"
        assert result.target.ref == source.ref and result.target.use == "evidence"
        assert words in result.request


def test_a_prohibition_is_bound_to_the_source_not_just_a_word():
    current = Source(
        SourceRef("record-7", "version-4"),
        "Drawing Board",
        task="canvas",
        label="v4",
        editable=True,
    )
    old = replace(current, ref=SourceRef("record-7", "version-3"), label="v3", current=False)
    other = app("Pong")
    for excluded in (
        "Drawing Board",
        "record-7",
        "canvas",
        "v4",
        "version-4",
        "record-7@version-4",
    ):
        text = f"غيّر لون العنوان إلى الأزرق. Do not edit {excluded}."
        result = resolve(ContextRequest(text, target=current.ref), [current, old, other])
        assert result.target.use == "evidence" and result.operation == "answer", excluded
    for excluded in ("the footer", "Pong", "Drawing Board v3", "record-7@version-3", "v3"):
        text = f"Change the title to blue. Do not edit {excluded}."
        result = resolve(ContextRequest(text, target=current.ref), [current, old, other])
        assert result.target.use == "working_copy" and result.operation == "edit", excluded
        assert result.target.ref == current.ref and result.request == text
    quoted = 'Change the title to "Do not edit Drawing Board."'
    assert (
        resolve(ContextRequest(quoted, target=current.ref), [current, old]).target.use
        == "working_copy"
    )


@pytest.mark.parametrize(
    "words",
    [
        "Do not edit Snake or Pong.",
        "Do not edit Pong or Snake.",
        "Do not edit Pong, Snake, or Paint.",
        "Do not make any changes to Pong or Snake.",
    ],
)
@pytest.mark.parametrize("as_reply", [True, False])
def test_exclusions_bind_all_named_applications_in_either_order(words, as_reply):
    sources = [SNAKE, app("Pong"), app("Paint")]
    text = "Change the title to blue. " + words
    for target in sources[:2]:
        request = ContextRequest(text, target=target.ref)
        if as_reply:
            request = ContextRequest("Make it bigger.", target=target.ref)
            question = resolve(request, sources).clarification
            request = replace(request, answer=Answer(question.id, text=text))
        result = resolve(request, sources)
        assert result.status == "ready" and result.operation == "answer"
        assert result.target.use == "evidence" and text in result.request


@pytest.mark.parametrize(
    "negative",
    [
        "Do not edit Pong or Paint.",
        "Do not make any changes to the footer.",
        "Do not edit Pong or the footer.",
    ],
)
def test_an_unrelated_object_list_cannot_nominate_a_target(negative):
    sources = [SNAKE, app("Pong"), app("Paint")]
    text = "Change the title to blue. " + negative
    result = resolve(ContextRequest(text, target=SNAKE.ref), sources)
    assert result.status == "ready" and result.operation == "edit" and result.request == text
    assert result.target.ref == SNAKE.ref and result.target.use == "working_copy"


@pytest.mark.parametrize("selection", ["shown", "target"])
def test_a_preexisting_unresolved_reply_survives_a_window_selection(selection):
    request = ContextRequest("Change the title to blue.")
    sources = [SNAKE, app("Pong")]
    question = resolve(request, sources).clarification
    correction = Answer(question.id, "snake@v1", "Do not edit Snake.")
    saved = Memory(answers=(correction,))
    selected = replace(request, **{selection: SNAKE.ref})
    result = resolve(selected, sources, memory=Memory.load(saved.dump()))
    assert result.clarification == question and not result.operation
    assert correction.text in result.request and result.memory.target is None


@pytest.mark.parametrize("withdrawn", [False, True])
@pytest.mark.parametrize("selection", [None, "shown", "target"])
def test_a_lost_target_confirmation_never_returns_as_consent(withdrawn, selection):
    sources = [SNAKE, app("Pong")]
    request = ContextRequest("Change the title to blue.")
    question = resolve(request, sources).clarification
    choice = Answer(question.id, "snake@v1", "Do not edit Snake." if withdrawn else "")
    first = resolve(replace(request, answer=choice), sources)
    empty = resolve(request, [], memory=Memory.load(first.memory.dump()))
    assert empty.status == "blocked" and not empty.operation and empty.target is None
    selected = replace(request, **{selection: SNAKE.ref}) if selection else request
    back = resolve(selected, sources, memory=Memory.load(empty.memory.dump()))
    assert back.status == "clarify" and back.clarification.id == question.id
    assert choice.text in back.request and back.memory.target is None
    assert back.target is None or back.target.use == "evidence"


def test_an_answered_target_can_still_wait_for_a_change_after_reload():
    sources = [SNAKE, app("Pong")]
    request = ContextRequest("Make it bigger.")
    first = resolve(request, sources).clarification
    choice = Answer(first.id, "snake@v1")
    asked = resolve(replace(request, answer=choice), sources)
    assert asked.clarification.code == "change" and asked.target.use == "evidence"
    again = resolve(request, sources, memory=Memory.load(asked.memory.dump()))
    assert again.clarification == asked.clarification and again.target.use == "evidence"
    reply = Answer(again.clarification.id, text="Enlarge the title font.")
    done = resolve(replace(request, answer=reply), sources, memory=again.memory)
    assert done.status == "ready" and done.target.ref == SNAKE.ref
    assert done.target.use == "working_copy"


_ORDERED = "Add combat.js and load it after game.js, without touching game.js."


@pytest.mark.parametrize(
    "text",
    [
        _ORDERED,
        _ORDERED + " Do not change styles.css. One loop only.",
        "Add theme.css before base.css, without changing base.css.",
        "Please add x.min.js and load it before core.min.js. Never change core.min.js.",
        "Insert HUD.js and load it after Game.js, without touching game.js or styles.css.",
        "Add extra.js, load extra.js after base.js. Do not edit base.js.",
    ],
)
@pytest.mark.parametrize("mode", ["target", "shown", "reply"])
def test_ordering_a_new_file_does_not_request_a_write_to_its_anchor(text, mode):
    assert read_request(text).operation == "edit"
    if mode == "reply":
        request = ContextRequest("Make it bigger.", target=SNAKE.ref)
        question = resolve(request, [SNAKE]).clarification
        request = replace(request, answer=Answer(question.id, text=text))
    else:
        request = ContextRequest(text, **{mode: SNAKE.ref})
    result = resolve(request, [SNAKE])
    replay = resolve(
        replace(request, answer=None), [SNAKE], memory=Memory.load(result.memory.dump())
    )
    for choice in (result, replay):
        assert choice.status == "ready" and choice.operation == "edit"
        assert choice.target.ref == SNAKE.ref and choice.target.use == "working_copy"
        assert text in choice.request
    readonly = resolve(ContextRequest(text, "answer", target=SNAKE.ref), [SNAKE])
    assert readonly.operation == "answer" and readonly.target.use == "evidence"


@pytest.mark.parametrize(
    "text",
    [
        _ORDERED + " Leave the application as it is.",
        _ORDERED + " Read-only please.",
        _ORDERED + " No changes allowed.",
        _ORDERED + " Do not make any changes.",
        _ORDERED + " Do not modify snake@v1.",
        _ORDERED + " Do not edit Pong or Snake.",
        _ORDERED[:-1] + " or the app.",
        _ORDERED[:-1] + " or Snake.",
        _ORDERED[:-1] + " or combat.js.",
        _ORDERED[:-1] + ", then update game.js.",
        _ORDERED + " Edit game.js.",
        "Edit game.js. " + _ORDERED,
        "Add game.js and load it after game.js, without touching game.js.",
        "Add combat.js and load it after game.js. Update game.js without editing game.js.",
        "Add combat.js and edit game.js, without touching game.js.",
        "Add combat.js after editing game.js, without touching game.js.",
        "Add combat.js and load it after game.js, without touching anything.",
        "Change the title after game.js, without touching game.js.",
    ],
)
@pytest.mark.parametrize("reply", [False, True])
def test_load_order_cannot_hide_a_contradiction_or_revive_a_withdrawn_edit(text, reply):
    sources = [SNAKE, app("Pong")]
    request = ContextRequest(text, "edit", target=SNAKE.ref)
    if reply:
        request = ContextRequest("Make it bigger.", "edit", target=SNAKE.ref)
        question = resolve(request, sources).clarification
        request = replace(request, answer=Answer(question.id, text=text))
    result = resolve(request, sources)
    replay = resolve(
        replace(request, answer=None), sources, memory=Memory.load(result.memory.dump())
    )
    for choice in (result, replay):
        assert choice.operation != "edit" and choice.target.use == "evidence"
        assert text in choice.request


def test_a_load_order_reference_never_hides_the_selected_source_identity():
    source = app("game.js")
    result = resolve(ContextRequest(_ORDERED, target=source.ref), [source])
    assert result.operation == "answer" and result.target.use == "evidence"
    assert result.target.ref == source.ref and result.request == _ORDERED
