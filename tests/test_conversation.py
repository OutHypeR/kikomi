import pytest

from kikomi.config import Character, load_config, load_character, ROOT
from kikomi.conversation import Conversation


def test_turns_group_speakers_and_trim():
    c = Conversation(max_turns=3)
    c.hear("Ana", "hi nova")
    c.hear("Ben", "hey")
    turn = c.take_turn()
    assert turn.messages == [{"role": "user", "content": "Ana: hi nova\nBen: hey"}]
    c.reply(turn, "Hi both!")
    c.hear("Ana", "how are you")
    turn = c.take_turn()
    assert [m["role"] for m in turn.messages] == ["user", "assistant", "user"]
    c.reply(turn, "Great")
    c.hear("Ben", "cool")
    msgs = c.take_turn().messages
    assert msgs[0]["role"] == "user" and len(msgs) <= 3


def test_background_chatter_waits_for_a_question():
    c = Conversation()
    c.hear("Ana", "nice weather", addressed=False)
    assert c.take_turn() is None
    c.hear("Ben", "nova, agree?")
    assert c.take_turn().text == "(overheard) Ana: nice weather\nBen: nova, agree?"


def test_a_turn_without_an_answer_goes_with_the_next_one():
    c = Conversation()
    c.hear("Ana", "nova, what's up?")
    turn = c.take_turn()
    c.hear("Ben", "nova?")
    c.unanswered(turn, waiting=False)
    turn = c.take_turn()
    assert turn.messages == [{"role": "user", "content": "Ana: nova, what's up?\nBen: nova?"}]
    c.unanswered(turn, waiting=False)
    assert c.take_turn() is None  # kept, but nobody is waiting for it any more


def test_a_corrected_reply_and_a_reset():
    c = Conversation()
    c.hear("Ana", "nova, count to three")
    turn = c.take_turn()
    c.reply(turn, "One, two, three!")
    c.reply(turn, "One, [cut off]")
    assert [m["content"] for m in c.history] == ["Ana: nova, count to three", "One, [cut off]"]
    c.hear("Ana", "nova, again")
    turn = c.take_turn()
    c.reset()
    c.reply(turn, "One, two...")  # finished after /reset: not remembered
    c.unanswered(turn, waiting=True)
    assert c.history == [] and c.pending == []


def test_questions_outlast_background_chatter():
    c = Conversation()
    c.hear("Ana", "nova, are you there?", user_id=5)
    for n in range(50):
        c.hear("Ben", f"chatter {n}", addressed=False)
    assert len(c.pending) == c.MAX_PENDING and c.waiting_for(5)


def test_wake_words():
    ch = Character(key="n", name="Nova", persona="", wake_words=["nova", "novah"])
    assert ch.addressed_in("hey Nova what's up")
    assert not ch.addressed_in("supernova is a word")
    # From a live test: "Hi Nova" was transcribed as one word.
    assert ch.addressed_in("Inova.") and ch.addressed_in("Heynova, you there?")
    assert not ch.addressed_in("Casanova was here") and not ch.addressed_in("innovation")


def test_example_config_and_character_load():
    cfg = load_config(ROOT / "config.example.yaml")
    assert cfg["llm"]["model"] == "claude-opus-5" and cfg["listening"]["mode"] == "wake"
    assert load_character("nova").name == "Nova"


def test_wake_word_forgives_near_misses():
    # From live tests: "Hey Nova" came out as "Hey, Noga." and "Inova."
    ch = Character(key="n", name="Nova", persona="", wake_words=["nova"])
    for heard in ["Hey, Noga.", "Inova.", "hey nora can you hear me", "Nava?", "Heynova"]:
        assert ch.addressed_in(heard), heard
    for heard in ["supernova", "I read a novel", "not now", "Noah said hi", "nope", "over there"]:
        assert not ch.addressed_in(heard), heard


def named(name):
    return Character(key="n", name="Nova", persona="", wake_words=["nova"]).renamed(name)


@pytest.mark.parametrize("name, heard", [
    ("Nova", "Nova\u4f60\u597d\u55ce"), ("Nova", "\u563fNova\u4f60\u5728\u55ce"), ("Nova", "Nova\u306f\u5143\u6c17\uff1f"),  # no spaces around it
    ("\u8afe\u74e6", "\u8afe\u74e6\u4f60\u597d\u55ce"), ("\u30eb\u30ca", "\u30eb\u30ca\u306f\u3069\u3046\uff1f"), ("\ub178\ubc14", "\ub178\ubc14\uc57c \uc548\ub155"),
    ("\u0928\u094b\u0935\u093e", "\u0928\u094b\u0935\u093e, \u0938\u0941\u0928\u094b"),  # Hindi writes vowels as separate marks
    ("Mei-Ling", "Hey Mei-Ling!"), ("Mei-Ling", "Mei Ling, hi"), ("Mei-Ling", "Meiling?"), ("O'Neil", "Hey O\u2019Neil"),
    ("Zo\u00eb", "Hey Zoe"), ("The Rock", "Hey Rock"), ("Al", "Hey Al"),
    ("Luna", "Lunar, tell me a joke"), ("Kate", "Hey Kade"), ("Kate", "I think Kat knows"),
])
def test_names_that_should_wake_it(name, heard):
    assert named(name).addressed_in(heard)


@pytest.mark.parametrize("name, heard", [
    ("Kate", "It's getting late."), ("Kate", "I hate this"), ("Kate", "Late again?"), ("Kate", "the skate park"),
    ("Rose", "He arose from his nose"), ("Art", "start the party"), ("Al", "a real deal"), ("Ray", "Hooray!"),
    ("The Rock", "the weather is nice"), ("Luna", "the lunar module"), ("Mei-Ling", "ling is a fish"),
    ("\u8afe\u74e6", "\u4f60\u597d\u55ce"),
])
def test_everyday_words_that_should_not(name, heard):
    assert not named(name).addressed_in(heard)
