"""Reply pipeline with fake model, voice and speaker - no Discord connection."""
import asyncio
from types import SimpleNamespace

from kikomi.config import DEFAULTS, Character
from kikomi.session import GuildSession
from kikomi.tts import DEFAULT_MOODS, Clip


class FakeLLM:
    def __init__(self, chunks, delay=0.0):
        self.chunks, self.delay, self.calls = chunks, delay, []

    async def stream(self, system, messages):
        self.calls.append((system, [dict(m) for m in messages]))
        for c in self.chunks:
            await asyncio.sleep(self.delay)
            yield c


class FakeTTS:
    async def synth(self, text, mood="neutral"):
        await asyncio.sleep(0.05 if "first" in text else 0.0)  # first clip is slowest
        return Clip(text.encode(), mood)  # the mood rides along in place of real filters


class FakeSpeaker:
    """Says everything instantly. (See test_talking.py for one that takes time.)"""

    talking, nearly_done = False, True

    def __init__(self):
        self.played, self.spoken, self.stopped = [], [], False

    def say(self, clip, sentence=""):
        self.played.append(clip.audio.decode())
        self.moods = getattr(self, "moods", []) + [clip.filters]
        self.spoken.append(sentence)

    def stop(self):
        self.stopped = True

    def nothing(self):
        pass

    hold = carry_on = close = nothing

    async def wait_idle(self):
        pass

    wait_until_heard = wait_idle


def make_session(llm):
    from kikomi.servers import ServerStore

    cfg = {**DEFAULTS, "privacy": {"require_opt_in": True, "post_transcripts": False}}
    bot = SimpleNamespace(cfg=cfg, llm=llm, servers=ServerStore(None, cfg),
                          consent=SimpleNamespace(allowed=lambda guild_id, user_id: True))
    s = GuildSession(bot, SimpleNamespace(id=1, name="test", get_member=lambda uid: None))
    s.tts = FakeTTS()
    s.character = Character(key="nova", name="Nova", persona="You are Nova.", wake_words=["nova"],
                            moods=DEFAULT_MOODS)
    s.speaker = FakeSpeaker()
    return s


def test_reply_is_spoken_in_order_and_remembered():
    llm = FakeLLM(["This is the first sentence. ", "Then a *grin* second one! ", "And **done**"])
    s = make_session(llm)

    async def run():
        s.conversation.hear("Ana", "hey nova")
        s._start_reply()
        await s._reply_task

    asyncio.run(run())
    assert s.speaker.played == ["This is the first sentence.", "Then a second one!", "And done"]
    assert s.conversation.history[-1] == {"role": "assistant",
                                          "content": "This is the first sentence. Then a *grin* second one! And **done**"}
    system, messages = llm.calls[0]
    assert "Discord voice channel" in system and messages == [{"role": "user", "content": "Ana: hey nova"}]


def test_wake_word_and_followup():
    s = make_session(FakeLLM([]))
    assert s._should_answer(5, "hey Nova", 0.0) and not s._should_answer(5, "hello there", 0.0)
    s._last_reply_to, s._last_reply_at = {5}, 1000.0  # bot finished answering user 5
    assert s._should_answer(5, "and what else", 1005.0)
    assert not s._should_answer(6, "and what else", 1005.0)  # someone else still needs the name
    assert not s._should_answer(5, "and what else", 1000.0 + 31)  # too late


def test_long_followup_that_started_in_time_counts():
    # The bug from the first live test: the answer started 17 s after the bot
    # stopped talking but ran for 5.5 s, so it finished after the window.
    s = make_session(FakeLLM([]))
    s.listen_cfg = {**s.listen_cfg, "followup_seconds": 20}
    s._last_reply_to, s._last_reply_at = {5}, 1000.0
    assert s._should_answer(5, "Oh, I didn't complete the pantheon", 1017.0)


def test_bot_builds_and_registers_commands(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    from kikomi.bot import KikomiBot
    from kikomi.config import ROOT, load_config

    bot = KikomiBot(load_config(ROOT / "config.example.yaml"))
    names = sorted(c.name for c in bot.tree.get_commands())
    assert names == ["character", "help", "join", "leave", "listen", "mode", "optin", "optout",
                     "rejoin", "reset", "say", "setup", "status", "stop", "transcripts", "voice"]


def test_help_lists_every_command(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    from kikomi.bot import HELP_TEXT, KikomiBot
    from kikomi.config import ROOT, load_config

    bot = KikomiBot(load_config(ROOT / "config.example.yaml"))
    missing = [c.name for c in bot.tree.get_commands() if c.name != "help" and f"/{c.name}" not in HELP_TEXT]
    assert missing == []  # add new commands to HELP_TEXT in kikomi/bot.py


class FakeInteraction:
    """Just enough of a Discord interaction to run a command."""

    def __init__(self, guild, user_id=5):
        self.guild, self.guild_id = guild, guild.id
        self.user = SimpleNamespace(id=user_id, voice=None)
        self.replies = []

        async def send_message(text, **kw):
            self.replies.append(text)

        self.response = SimpleNamespace(send_message=send_message)


def test_listen_stop_say_and_status_commands(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    from kikomi.bot import KikomiBot
    from kikomi.config import ROOT, load_config

    bot = KikomiBot(load_config(ROOT / "config.example.yaml"))
    guild = SimpleNamespace(id=1, name="test", get_member=lambda uid: None)
    cmd = {c.name: c for c in bot.tree.get_commands()}
    i = FakeInteraction(guild)
    session = bot.session(guild)
    monkeypatch.setattr(bot.consent, "allowed", lambda g, u: True)

    # /listen off: nobody is heard, even people who opted in
    asyncio.run(cmd["listen"].callback(i, SimpleNamespace(value="off")))
    assert not session._allowed(5) and "stopped listening" in i.replies[-1]
    asyncio.run(cmd["listen"].callback(i, SimpleNamespace(value="on")))
    assert session._allowed(5)

    # not in a voice channel: /stop and /say explain instead of failing
    asyncio.run(cmd["stop"].callback(i))
    assert "not in a voice channel" in i.replies[-1]

    # in a voice channel: /stop cuts the bot off, /say speaks in the chosen mood
    stopped, said = [], []
    session.vc = SimpleNamespace(is_connected=lambda: True, channel=SimpleNamespace(mention="#kikomi-test"))
    monkeypatch.setattr(session, "stop_talking", lambda: stopped.append(True))

    async def fake_speak(text, mood="happy"):
        said.append((text, mood))

    monkeypatch.setattr(session, "speak", fake_speak)
    asyncio.run(cmd["stop"].callback(i))
    assert stopped == [True]
    asyncio.run(cmd["say"].callback(i, "Hello everyone!", "happy"))
    assert said == [("Hello everyone!", "happy")]
    asyncio.run(cmd["say"].callback(i, "Hi", "grumpy"))
    assert "don't have a `grumpy` mood" in i.replies[-1] and len(said) == 1

    # /status tells you whether you can be heard
    asyncio.run(cmd["status"].callback(i))
    assert "#kikomi-test" in i.replies[-1] and "You've opted in" in i.replies[-1]


def test_moods_follow_the_tags_and_stay_out_of_the_transcript():
    llm = FakeLLM(["[happy] You actually beat it? ", "That's amazing! ", "[sad] I never got past the first boss... ", "[wink] ok"])
    s = make_session(llm)

    async def run():
        s.conversation.hear("Ana", "nova I beat it")
        s._start_reply()
        await s._reply_task

    asyncio.run(run())
    assert s.speaker.played == ["You actually beat it?", "That's amazing!", "I never got past the first boss...", "[wink] ok"]
    assert s.speaker.moods == ["happy", "happy", "sad", "sad"]  # a mood lasts until the next tag; unknown tags stay text
    assert s.conversation.history[-1]["content"].startswith("[happy] You actually")  # remembered with tags
    system, _ = llm.calls[0]
    assert "[happy]" in system and "[shy]" in system  # the AI is told which moods it can use


def test_unaddressed_lines_are_marked_overheard():
    s = make_session(FakeLLM(["[neutral] Sure."]))
    s.vc = SimpleNamespace(channel=SimpleNamespace(members=[]))  # it's in a voice channel

    async def run():
        from kikomi.listener import Utterance
        s.bot.transcriber = SimpleNamespace(transcribe=lambda audio, hotwords=None, languages=None: next(lines))
        s.bot.stt_executor = None
        silence = bytes(3840)
        await s._on_utterance(Utterance(5, silence, 0.0))  # no wake word: overheard
        await s._on_utterance(Utterance(5, silence, 0.0))  # says the name: answered
        await s._reply_task

    lines = iter(["I beat the pantheon", "hey nova, what do you think?"])
    asyncio.run(run())
    first_turn = [m for m in s.bot.llm.calls[0][1] if m["role"] == "user"][-1]["content"]
    assert first_turn.splitlines() == ["(overheard) User 5: I beat the pantheon", "User 5: hey nova, what do you think?"]


def test_interrupting_keeps_the_bot_listening():
    # The bug from the second live test: stopping the voice used vc.stop(),
    # which on the listening client also stops hearing anyone.
    from kikomi.speaker import Speaker

    calls = []
    vc = SimpleNamespace(is_playing=lambda: True, stop=lambda: calls.append("stop"),
                         stop_playing=lambda: calls.append("stop_playing"))

    async def run():
        speaker = Speaker(lambda: vc)
        speaker.stop()
        speaker.close()

    asyncio.run(run())
    assert calls == ["stop_playing", "stop_playing"]  # never the stop() that also stops listening


def test_restart_leaves_leftover_voice_channels(monkeypatch):
    # After a crash or forced stop, Discord still shows the bot in the channel;
    # on start-up it should leave. A channel it joined this time is left alone.
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    from kikomi.bot import KikomiBot
    from kikomi.config import ROOT, load_config

    bot = KikomiBot(load_config(ROOT / "config.example.yaml"))
    left = []

    def guild(gid, in_voice):
        async def change_voice_state(channel):
            left.append(gid)

        me = SimpleNamespace(voice=SimpleNamespace(channel=SimpleNamespace(name="vc")) if in_voice else None)
        return SimpleNamespace(id=gid, name=f"g{gid}", me=me, change_voice_state=change_voice_state)

    guilds = [guild(1, True), guild(2, False), guild(3, True)]
    monkeypatch.setattr(KikomiBot, "guilds", property(lambda self: guilds))
    bot.sessions[3] = SimpleNamespace(connected=True)  # joined after starting up: keep it

    asyncio.run(bot.leave_leftover_channels())
    assert left == [1]


def test_shutdown_leaves_voice_first(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    import discord

    from kikomi.bot import KikomiBot
    from kikomi.config import ROOT, load_config

    bot = KikomiBot(load_config(ROOT / "config.example.yaml"))
    order = []

    async def leave():
        order.append("left voice")

    async def parent_close(self):
        order.append("closed")

    bot.sessions[1] = SimpleNamespace(connected=True, leave=leave)
    bot.sessions[2] = SimpleNamespace(connected=False, leave=leave)
    monkeypatch.setattr(discord.Client, "close", parent_close)
    asyncio.run(bot.close())
    assert order == ["left voice", "closed"]


def test_greeting_can_be_answered_without_the_name():
    # From live tests: after /join and the greeting, "How are you doing today?"
    # was ignored for lacking the name.
    s = make_session(FakeLLM([]))
    s.vc = None

    class FakeChannel:
        name = "vc"
        async def connect(self, **kw):
            return SimpleNamespace(listen=lambda sink, after=None: None, is_connected=lambda: True,
                                   channel=SimpleNamespace(id=9, name="vc"))

    async def fake_speak(text, mood="happy"):
        pass

    s.speak = fake_speak
    s.character.greeting = "Hey everyone!"
    asyncio.run(s.join(FakeChannel(), invited_by=5))
    now = __import__("time").monotonic()
    assert s._should_answer(5, "How are you doing today?", now)  # the person who ran /join
    assert not s._should_answer(6, "How are you doing today?", now)  # others still use the name


def test_leave_explains_a_leftover_from_a_sudden_stop(monkeypatch):
    # From live tests: after a forced stop the bot kept showing in the channel for
    # ~30s whatever the new run did. /leave still asks Discord, and says honestly
    # that Discord clears it on its own.
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    from kikomi.bot import KikomiBot
    from kikomi.config import ROOT, load_config

    bot = KikomiBot(load_config(ROOT / "config.example.yaml"))
    left, replies = [], []

    async def change_voice_state(channel):
        left.append(channel)

    g = SimpleNamespace(id=1, name="test", change_voice_state=change_voice_state,
                        me=SimpleNamespace(voice=SimpleNamespace(channel=SimpleNamespace(name="vc"))))
    interaction = SimpleNamespace(guild=g, guild_id=1, response=SimpleNamespace(
        send_message=lambda text, **kw: asyncio.sleep(0, replies.append(text))))
    leave = next(c for c in bot.tree.get_commands() if c.name == "leave")

    asyncio.run(leave.callback(interaction))
    assert left == [None] and "within about 30 seconds" in replies[-1]

    # A connection that was lost may come back by itself, so that needs leaving too.
    bot.sessions[1] = SimpleNamespace(vc=object(), connected=False, leave=lambda: asyncio.sleep(0, left.append("vc")))
    asyncio.run(leave.callback(interaction))
    assert left == [None, "vc"] and replies[-1] == "Bye for now!"


def test_stop_request_shuts_down_properly(monkeypatch, tmp_path):
    # `python -m kikomi --stop` creates the stop file; the bot then leaves voice
    # and closes, instead of being killed and lingering in the channel.
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    import kikomi.bot as botmod
    from kikomi.bot import KikomiBot
    from kikomi.config import ROOT, load_config

    stop_file = tmp_path / "stop"
    monkeypatch.setattr(botmod, "STOP_FILE", stop_file)
    bot = KikomiBot(load_config(ROOT / "config.example.yaml"))
    closed = []

    async def fake_close():
        closed.append(True)

    monkeypatch.setattr(bot, "close", fake_close)
    monkeypatch.setattr(bot, "is_closed", lambda: bool(closed))
    stop_file.touch()
    asyncio.run(asyncio.wait_for(bot._watch_for_stop(), 5))
    assert closed == [True] and not stop_file.exists()


# ---- /join, /optout and @mentions --------------------------------------------


def make_bot(monkeypatch, tmp_path, **settings):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    import kikomi.bot as botmod
    from kikomi.config import load_config

    monkeypatch.setattr(botmod, "ROOT", tmp_path)  # opt-ins and server settings go here
    cfg = load_config(tmp_path / "no-config.yaml")
    return botmod.KikomiBot({**cfg, **settings})


class FakeChannel:
    """A voice channel, and what the bot may do in it."""

    id, name, mention, user_limit = 9, "vc", "#vc", 0

    def __init__(self, error=None, members=(), user_limit=0, **denied):
        self.error, self.members, self.user_limit = error, list(members), user_limit
        allowed = dict(view_channel=True, connect=True, speak=True, move_members=False)
        self.permissions = SimpleNamespace(**{**allowed, **denied})

    def permissions_for(self, member):
        return self.permissions

    async def connect(self, **kw):
        raise self.error


def join(bot, channel, command="join", timed_out=False):
    """Run /join in this channel, and return what the bot says."""
    said = []

    async def say(text, **kw):
        said.append(text)

    me = SimpleNamespace(is_timed_out=lambda: timed_out)
    guild = SimpleNamespace(id=1, name="test", me=me, get_member=lambda uid: None)
    i = SimpleNamespace(guild=guild, guild_id=1, user=SimpleNamespace(id=5, voice=SimpleNamespace(channel=channel)),
                        response=SimpleNamespace(send_message=say, defer=lambda **kw: asyncio.sleep(0)),
                        followup=SimpleNamespace(send=say))
    cmd = next(c for c in bot.tree.get_commands() if c.name == command)
    asyncio.run(cmd.callback(i))
    return said


def test_join_says_what_is_wrong(monkeypatch, tmp_path):
    bot = make_bot(monkeypatch, tmp_path)
    for command in ("join", "rejoin"):
        # Without Connect, Discord never counts Speak as allowed, so that may well be fine.
        assert join(bot, FakeChannel(connect=False, speak=False), command) == [
            "I'm not allowed to use #vc. Give me **Connect** there (and **Speak**, if that's off too), then try again."]
        [said] = join(bot, FakeChannel(view_channel=False, connect=False, speak=False), command)
        assert "Give me **View Channel** there (and **Connect** and **Speak**, if they're off too)" in said
        assert join(bot, FakeChannel(speak=False), command) == [
            "I'm not allowed to use #vc. Give me **Speak** there, then try again."]
        [said] = join(bot, FakeChannel(connect=False, speak=False), command, timed_out=True)
        assert "time-out" in said and "Give me" not in said
        assert join(bot, FakeChannel(user_limit=2, members=["Ana", "Ben"]), command) == ["#vc is full."]
        [said] = join(bot, FakeChannel(asyncio.TimeoutError()), command)  # an error without a message
        assert "took too long" in said
        [said] = join(bot, FakeChannel(RuntimeError("Already connected to a voice channel.")), command)
        assert said.endswith("Already connected to a voice channel.")
    # A full channel is fine if the bot may move people: Discord lets it in.
    [said] = join(bot, FakeChannel(RuntimeError("got as far as connecting"), user_limit=1, members=["Ana"],
                                   move_members=True))
    assert "got as far as connecting" in said


def test_optout_and_listen_off_reach_the_session(monkeypatch, tmp_path):
    bot = make_bot(monkeypatch, tmp_path)
    cmd = {c.name: c for c in bot.tree.get_commands()}
    i = FakeInteraction(SimpleNamespace(id=1, name="test", get_member=lambda uid: None))
    asyncio.run(cmd["optin"].callback(i))
    asyncio.run(cmd["optout"].callback(i))  # the bot has never been in voice here: nothing to forget
    asyncio.run(cmd["listen"].callback(i, SimpleNamespace(value="off")))
    forgotten = []
    monkeypatch.setattr(bot.session(i.guild), "stop_hearing", lambda user_id=None: forgotten.append(user_id))
    asyncio.run(cmd["optout"].callback(i))
    asyncio.run(cmd["listen"].callback(i, SimpleNamespace(value="off")))
    assert forgotten == [5, None] and not bot.consent.allowed(1, 5)


def test_optout_counts_when_opt_in_is_switched_off(monkeypatch, tmp_path):
    def command(name):
        i = FakeInteraction(SimpleNamespace(id=1, name="test", get_member=lambda uid: None))
        asyncio.run(next(c for c in bot.tree.get_commands() if c.name == name).callback(i))
        return i.replies[-1]

    everyone = {"require_opt_in": False, "post_transcripts": False}
    bot = make_bot(monkeypatch, tmp_path, privacy=everyone)
    session = bot.session(SimpleNamespace(id=1, name="test"))
    assert session._allowed(5) and "I can hear you" in command("status")
    command("optout")
    assert not session._allowed(5) and session._allowed(6)
    assert "You've opted out" in command("status")

    bot = make_bot(monkeypatch, tmp_path, privacy=everyone)  # after a restart
    assert not bot.consent.allowed(1, 5) and bot.consent.allowed(1, 6) and bot.consent.allowed(2, 5)
    command("optin")
    assert bot.consent.allowed(1, 5)
    bot = make_bot(monkeypatch, tmp_path)  # with opt-in switched on again
    assert bot.consent.allowed(1, 5) and not bot.consent.allowed(1, 6)
    command("optout")
    assert not bot.consent.allowed(1, 5) and "You haven't opted in" in command("status")


def test_mention_limit():
    from kikomi.bot import MentionLimit

    now = [1000.0]
    limit = MentionLimit(2, clock=lambda: now[0])
    assert limit.refusal(5) is None and limit.refusal(5) is None
    assert "Give me a minute" in limit.refusal(5)  # told once...
    assert limit.refusal(5) == "" and limit.refusal(5) == ""  # ...and then ignored
    assert limit.refusal(6) is None  # everyone has their own limit
    now[0] += 61
    assert limit.refusal(5) is None and limit.refusal(5) is None and limit.refusal(5)
    assert all(MentionLimit(0).refusal(5) is None for _ in range(100))  # 0 = no limit


def test_mentions_are_answered_limited_and_explained(monkeypatch, tmp_path):
    import contextlib

    from kikomi.bot import KikomiBot

    bot = make_bot(monkeypatch, tmp_path, text_chat={"mentions_per_minute": 3})
    me = SimpleNamespace(id=77)
    monkeypatch.setattr(KikomiBot, "user", property(lambda self: me))
    guild = SimpleNamespace(id=1, name="test", get_member=lambda uid: None)
    replies = []

    class Broken:
        async def stream(self, system, messages):
            raise RuntimeError("Your credit balance is too low to access the Anthropic API.")
            yield

    def mention(text="hi"):
        async def reply(text, **kw):
            replies.append(text)

        return SimpleNamespace(author=SimpleNamespace(id=5, bot=False, display_name="Ana"), guild=guild, mentions=[me],
                               content=f"<@77> {text}", reply=reply,
                               channel=SimpleNamespace(typing=contextlib.nullcontext))

    async def run(times=1):
        await asyncio.gather(*[bot.on_message(mention()) for _ in range(times)])

    bot.llm = FakeLLM(["[happy] Hi Ana!"])
    asyncio.run(run())
    assert replies == ["Hi Ana!"]
    bot.llm = FakeLLM([])  # the AI declined
    asyncio.run(run())
    assert "don't have an answer" in replies[-1]
    bot.llm = Broken()
    asyncio.run(run())
    assert replies[-1] == "Sorry, my brain glitched: the AI account has run out of credit."
    bot.llm = FakeLLM(["More!"])
    asyncio.run(run(times=20))
    assert len(replies) == 4 and "Give me a minute" in replies[-1] and bot.llm.calls == []
