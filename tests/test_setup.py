"""Per-server settings: languages, /setup, the first-time notice, and who can change things."""
import asyncio
from types import SimpleNamespace

import numpy as np
import pytest

from kikomi.stt import Transcriber


class FakeWhisper:
    """Pretends to detect languages; scores are what the real model returns."""

    def __init__(self, scores):
        self.scores, self.detected = scores, 0

    def detect_language(self, audio):
        self.detected += 1
        return self.scores[0][0], self.scores[0][1], self.scores


def pick(languages, scores):
    t = Transcriber()
    t._model = FakeWhisper(scores)
    return t._pick_language(np.zeros(16000, dtype=np.float32), languages), t._model.detected


def test_language_is_only_chosen_from_the_servers_list():
    # From live tests: short English clips were heard as Polish, French and Japanese.
    polish_guess = [("pl", 0.41), ("en", 0.38), ("zh", 0.05), ("fr", 0.04)]
    assert pick(["en"], polish_guess) == ("en", 0)  # one language: nothing to guess
    assert pick(["en", "zh"], polish_guess) == ("en", 1)  # best of the allowed ones
    assert pick(["zh", "ja"], [("en", 0.9), ("ja", 0.06), ("zh", 0.03)]) == ("ja", 1)
    assert pick(None, polish_guess) == (None, 0)  # no list: Whisper chooses freely


@pytest.fixture
def bot(monkeypatch, tmp_path):
    from kikomi.bot import KikomiBot
    from kikomi.config import ROOT, load_config
    from kikomi.servers import ServerStore

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    b = KikomiBot(load_config(ROOT / "config.example.yaml"))
    b.servers = ServerStore(tmp_path / "servers.json", b.cfg)
    return b


def guild(gid=1):
    return SimpleNamespace(id=gid, name=f"server{gid}", get_member=lambda uid: None)


def test_new_servers_default_to_english_only(bot):
    s = bot.session(guild())
    assert s.settings.languages == ["en"] and not s.settings.set_up


def test_setup_menu_saves_this_servers_choices(bot, tmp_path):
    from kikomi.servers import ServerStore
    from kikomi.setup_menu import SetupMenu

    async def run():
        session = bot.session(guild(1))
        menu = SetupMenu(session, owner_id=42)
        import discord

        by_name = {item.placeholder: item for item in menu.children if isinstance(item, discord.ui.Select)}
        languages, mode = by_name["Languages people speak here"], by_name["When to answer"]
        transcripts = by_name["Transcripts"]
        save = next(item for item in menu.children if isinstance(item, discord.ui.Button) and item.label == "Save")
        replies = []
        interaction = SimpleNamespace(user=SimpleNamespace(id=42), response=SimpleNamespace(
            defer=lambda: asyncio.sleep(0),
            edit_message=lambda **kw: asyncio.sleep(0, replies.append(kw["content"]))))

        # Choosing in the dropdowns (Discord fills in .values before calling back)
        languages._values = ["en", "zh"]
        await languages.callback(interaction)
        mode._values = ["always"]
        await mode.callback(interaction)
        transcripts._values = ["off"]
        await transcripts.callback(interaction)
        assert session.settings.languages == ["en"]  # nothing saved until Save

        await save.callback(interaction)
        return session, replies

    session, replies = asyncio.run(run())
    saved = ServerStore(tmp_path / "servers.json", bot.cfg).get(1)
    assert saved.languages == ["en", "zh"] and saved.mode == "always" and not saved.transcripts and saved.set_up
    assert session.mode == "always" and "English, Chinese" in replies[-1]
    assert bot.session(guild(2)).settings.languages == ["en"]  # other servers unaffected


def test_only_the_person_who_opened_setup_can_use_it(bot):
    from kikomi.setup_menu import SetupMenu

    async def run():
        menu = SetupMenu(bot.session(guild()), owner_id=42)
        told = []
        someone_else = SimpleNamespace(user=SimpleNamespace(id=7), response=SimpleNamespace(
            send_message=lambda text, **kw: asyncio.sleep(0, told.append(text))))
        return await menu.interaction_check(someone_else), told

    allowed, told = asyncio.run(run())
    assert not allowed and "Run /setup yourself" in told[0]


def test_join_mentions_setup_until_it_has_been_done(bot, monkeypatch):
    from kikomi.bot import FIRST_TIME_NOTICE

    g = guild()
    session = bot.session(g)

    async def fake_join(channel, invited_by=None):
        pass

    monkeypatch.setattr(session, "join", fake_join)
    join = next(c for c in bot.tree.get_commands() if c.name == "join")
    sent = []
    interaction = SimpleNamespace(
        guild=g, guild_id=g.id, user=SimpleNamespace(id=5, voice=SimpleNamespace(channel=object())),
        response=SimpleNamespace(defer=lambda **kw: asyncio.sleep(0)),
        followup=SimpleNamespace(send=lambda text, **kw: asyncio.sleep(0, sent.append(text))))

    asyncio.run(join.callback(interaction))
    assert any(FIRST_TIME_NOTICE in text for text in sent)
    session.update(set_up=True)
    sent.clear()
    asyncio.run(join.callback(interaction))
    assert not any(FIRST_TIME_NOTICE in text for text in sent)


def test_settings_commands_are_for_server_managers_only(bot):
    managers_only = {c.name for c in bot.tree.get_commands()
                     if c.default_permissions is not None and c.default_permissions.manage_guild}
    assert managers_only == {"setup", "mode", "character", "voice", "say", "transcripts"}


def test_transcripts_can_go_to_a_chosen_channel(bot):
    posted = {"voice": [], "logs": []}

    def channel(name, can_post=True):
        async def send(text, **kw):
            posted[name].append(text)
        perms = SimpleNamespace(view_channel=True, send_messages=can_post)
        return SimpleNamespace(id=hash(name) % 1000, mention=f"#{name}", send=send,
                               permissions_for=lambda member: perms)

    voice_chat, logs, locked = channel("voice"), channel("logs"), channel("locked", can_post=False)
    g = SimpleNamespace(id=1, name="server1", get_member=lambda uid: None, me=object(),
                        get_channel=lambda cid: {logs.id: logs, locked.id: locked}.get(cid))
    session = bot.session(g)
    session.vc = SimpleNamespace(channel=voice_chat, is_connected=lambda: True)
    command = next(c for c in bot.tree.get_commands() if c.name == "transcripts")
    replies = []
    interaction = SimpleNamespace(guild=g, guild_id=1, response=SimpleNamespace(
        send_message=lambda text, **kw: asyncio.sleep(0, replies.append(text))))

    def to(value):
        return SimpleNamespace(value=value)

    asyncio.run(session._post_transcript("OutHype: hi nova", "Hey!"))
    assert len(posted["voice"]) == 1  # by default: the voice channel's own chat

    asyncio.run(command.callback(interaction, to("channel"), logs))
    asyncio.run(session._post_transcript("OutHype: hi nova", "Hey!"))
    assert len(posted["logs"]) == 1 and len(posted["voice"]) == 1 and "#logs" in replies[-1]

    asyncio.run(command.callback(interaction, to("channel"), locked))  # the bot can't post there
    assert "can't post in #locked" in replies[-1] and session.settings.transcript_channel == logs.id

    asyncio.run(command.callback(interaction, to("channel"), None))  # forgot to pick one
    assert "Pick the channel too" in replies[-1]

    asyncio.run(command.callback(interaction, to("off"), None))
    asyncio.run(session._post_transcript("OutHype: hi nova", "Hey!"))
    assert len(posted["logs"]) == 1 and "not posted" in replies[-1]

    asyncio.run(command.callback(interaction, to("voice"), None))
    asyncio.run(session._post_transcript("OutHype: hi nova", "Hey!"))
    assert len(posted["voice"]) == 2


def test_setup_offers_the_languages_from_config_yaml(bot):
    import discord

    from kikomi.setup_menu import SetupMenu

    async def offered():
        menu = SetupMenu(bot.session(guild()), owner_id=42)
        languages = next(i for i in menu.children if isinstance(i, discord.ui.Select) and "Languages" in i.placeholder)
        return {option.value: option for option in languages.options}

    bot.cfg["stt"] = {**bot.cfg["stt"], "languages": ["en", "cs", "ro", "he"]}
    options = asyncio.run(offered())
    assert len(options) == 25 and {"en", "cs", "ro", "he"} <= options.keys()
    assert options["cs"].label == "Czech" and options["cs"].default and not options["ja"].default
    bot.session(guild()).update(languages=["hu"])  # what this server chose, and what config.yaml says
    options = asyncio.run(offered())
    assert options["hu"].default and "cs" in options and not options["cs"].default


@pytest.mark.parametrize("written, languages", [
    ("[en, no]", ["en", "no"]),  # YAML reads that "no" as false
    ("en", ["en"]), ("no", ["no"]), ("[]", []), ("", []),
])
def test_ways_to_write_the_languages_in_config_yaml(tmp_path, written, languages):
    from kikomi.config import load_config

    path = tmp_path / "config.yaml"
    path.write_text(f"stt:\n  languages: {written}\n", encoding="utf-8")
    assert load_config(path)["stt"]["languages"] == languages


def test_every_language_has_a_name():
    from kikomi.servers import language_name
    from kikomi.stt import known_languages

    assert [code for code in known_languages() if language_name(code) == code] == []


class NoisyWhisper:
    """Hears this in everything, and says how likely it is that nobody spoke."""

    def __init__(self, text, no_speech_prob):
        self.segment = SimpleNamespace(text=text, no_speech_prob=no_speech_prob, avg_logprob=-0.9)

    def transcribe(self, audio, **kw):
        self.audio = audio
        return [self.segment], None


def test_whisper_gets_a_moment_of_silence_first():
    # Discord's recordings start right on the first word, and Whisper then drops
    # it: "Nova, can you hear me?" came out as "Can you hear me?".
    t = Transcriber()
    t._model = NoisyWhisper("Nova, can you hear me?", 0.05)
    speech = np.full(16000, 0.25, dtype=np.float32)
    assert t.transcribe(speech, "Nova", ["en"]) == "Nova, can you hear me?"
    lead = len(t._model.audio) - len(speech)
    assert lead >= 0.2 * 16000 and not t._model.audio[:lead].any()
    assert t._model.audio.dtype == np.float32 and (t._model.audio[lead:] == speech).all()


@pytest.mark.parametrize("text, no_speech_prob, kept", [
    (" Thank you.", 0.05, True), (" Bye!", 0.17, True), (" You", 0.1, True),
    (" Thank you.", 0.7, False), (" You", 0.63, False),  # what coughs and typing come out as
    (" Thanks for watching!", 0.05, False), (" Yeah.", 0.5, True),
])
def test_polite_words_are_kept_unless_they_were_noise(text, no_speech_prob, kept):
    t = Transcriber()
    t._model = NoisyWhisper(text, no_speech_prob)
    assert t.transcribe(np.zeros(16000, dtype=np.float32), "Nova", ["en"]) == (text.strip() if kept else "")


@pytest.mark.parametrize("supported, chosen", [
    ({"float32", "int8", "int8_float32"}, "int8"),  # a GTX 10 series card
    ({"float16", "float32", "int8", "int8_float16"}, "float16"),
])
def test_whisper_uses_what_the_graphics_card_supports(monkeypatch, supported, chosen):
    import ctranslate2
    import faster_whisper

    loaded = []
    monkeypatch.setattr(ctranslate2, "get_supported_compute_types", lambda device: supported)
    monkeypatch.setattr(faster_whisper, "WhisperModel", lambda name, **kw: loaded.append(kw))
    Transcriber()._load("auto")
    assert loaded == [{"device": "cuda", "compute_type": chosen}]


def test_whisper_uses_the_processor_without_a_graphics_card(monkeypatch):
    import ctranslate2
    import faster_whisper

    def no_card(device):
        raise RuntimeError("CUDA driver not found")

    loaded = []
    monkeypatch.setattr(ctranslate2, "get_supported_compute_types", no_card)
    monkeypatch.setattr(faster_whisper, "WhisperModel", lambda name, **kw: loaded.append(kw))
    Transcriber()._load("auto")
    assert loaded == [{"device": "cpu", "compute_type": "int8"}]
