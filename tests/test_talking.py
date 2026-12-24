"""Whole conversations in a pretend call: interruptions, short answers, things
going wrong, and opting out.

The pretend call plays a sentence until the test says it has ended, so the
tests decide what happens when.
"""
import asyncio
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import discord
import numpy as np
import pytest

from kikomi import audio, session, speaker
from kikomi.config import DEFAULTS, Character
from kikomi.listener import Utterance
from kikomi.servers import ServerStore
from kikomi.session import GuildSession
from kikomi.speaker import Speaker
from kikomi.tts import DEFAULT_MOODS, Clip

ANA, BEN = 5, 6
NAMES = {ANA: "Ana", BEN: "Ben"}
LOUD = (np.ones(960 * 2, dtype=np.int16) * 3000).tobytes()  # 20 ms of loud audio


class Sound(discord.AudioSource):
    """A clip being played. (The pretend voice makes clips of words, not sound.)"""

    def __init__(self, file, **options):
        self.words = Path(file).read_text(encoding="utf-8")

    def read(self):
        return bytes(3840)


class FakeCall:
    """The voice connection."""

    def __init__(self):
        self.source, self.paused, self.sinks, self.posted = None, False, [], []
        self.said = []  # everything the bot has started saying out loud
        self.connected = True
        self.channel = SimpleNamespace(id=9, name="vc", mention="#vc", send=self._send,
                                       members=[SimpleNamespace(id=uid, bot=False) for uid in NAMES])

    async def _send(self, text, **kw):
        self.posted.append(text)

    def is_connected(self):
        return self.connected

    async def disconnect(self, force=False):
        self.connected = False

    def stop_listening(self):
        pass

    def listen(self, sink, after=None):
        self.sinks.append(sink)
        self.listening_stopped = after

    def play(self, source, after=None):
        self.source, self.after, self.paused = source, after, False
        self.said.append(source.original.words)

    def is_playing(self):
        return self.source is not None and not self.paused

    def is_paused(self):
        return self.source is not None and self.paused

    def pause(self):
        self.paused = True

    def resume(self):
        self.paused = False

    def stop_playing(self):
        if self.source:
            self.source = None
            self.after(None)

    end_sentence = stop_playing

    def stop(self):
        raise AssertionError("on the real one, this stops hearing people too")

    def play_for(self, seconds):
        for _ in range(round(seconds / 0.02)):
            self.source.read()


class FakeAI:
    """Gives these replies in order. A reply is a list of pieces of text, or
    seconds to wait, or an error."""

    def __init__(self, *replies):
        self.replies, self.asked = list(replies), []

    async def stream(self, system, messages):
        self.asked.append([dict(m) for m in messages])
        for piece in self.replies.pop(0):
            if isinstance(piece, Exception):
                raise piece
            if isinstance(piece, str):
                yield piece
            else:
                await asyncio.sleep(piece)

    @property
    def last_question(self):
        return self.asked[-1][-1]["content"]


class FakeVoice:
    """Every sentence takes three seconds to say."""

    async def synth(self, text, mood="neutral"):
        return Clip(text.encode(), seconds=3.0)


class Talk:
    """A session in a call, and people saying things in it."""

    def __init__(self, *replies, mode="wake", timeout_s=60, tts=None):
        cfg = {**DEFAULTS, "llm": {**DEFAULTS["llm"], "timeout_s": timeout_s}}
        self.ai, self.call, self.heard = FakeAI(*replies), FakeCall(), ""
        self.opted_in = {ANA, BEN}
        self.bot = SimpleNamespace(
            cfg=cfg, llm=self.ai, servers=ServerStore(None, cfg), stt_executor=None,
            consent=SimpleNamespace(allowed=lambda guild, uid: uid in self.opted_in),
            transcriber=SimpleNamespace(transcribe=lambda audio, name, languages: self.heard))
        guild = SimpleNamespace(id=1, name="test", get_channel=lambda cid: None,
                                get_member=lambda uid: SimpleNamespace(display_name=NAMES[uid]))
        self.session = GuildSession(self.bot, guild)
        self.session.settings.mode = mode
        self.session.character = Character(key="nova", name="Nova", persona="You are Nova.",
                                           wake_words=["nova"], moods=DEFAULT_MOODS)
        self.session.tts = tts or FakeVoice()
        self.session.vc = self.call
        self.session.speaker = self.speaker = Speaker(lambda: self.call)
        self.memory = self.session.conversation

    async def starts_talking(self, who):
        self.session._on_speech_start(who)
        await asyncio.sleep(0)

    async def finishes(self, who, text, brief=False):
        self.heard = text
        await self.session._on_utterance(Utterance(who, bytes(3840), time.monotonic(), brief))

    async def says(self, who, text):
        await self.starts_talking(who)
        await self.finishes(who, text)

    async def until(self, condition):
        async def wait():
            while not condition():
                await asyncio.sleep(0.01)

        await asyncio.wait_for(wait(), 3)

    async def saying(self, *sentences):
        """Wait until the bot has started on the last of these, letting the others end."""
        for i, sentence in enumerate(sentences):
            if i:
                self.call.end_sentence()
            await self.until(lambda: self.speaker.spoken[-1:] == [sentence] and self.call.source)

    async def done(self):
        """Let the bot finish everything it's saying."""
        while self.session._reply_task and not self.session._reply_task.done():
            self.call.end_sentence()
            await asyncio.sleep(0.01)


def talk(scene, *replies, **options):
    """Run a scene in a call where the bot gives these replies."""

    async def run():
        t = Talk(*replies, **options)
        try:
            await asyncio.wait_for(scene(t), 10)
        finally:
            t.session.stop_talking()
            t.speaker.close()

    asyncio.run(run())


@pytest.fixture(autouse=True)
def no_ffmpeg(monkeypatch):
    monkeypatch.setattr(discord, "FFmpegPCMAudio", Sound)


PLAN = ["First we make a plan. ", "Then we follow the plan. ", "And then we find the treasure."]


# ---- talking over the bot ---------------------------------------------------


def test_a_cough_only_pauses_the_bot():
    async def scene(t):
        await t.says(ANA, "Nova, what's the plan?")
        await t.saying("First we make a plan.")
        sentence = t.call.source
        await t.starts_talking(ANA)
        assert t.call.is_paused()  # quiet while she might be saying something
        await t.finishes(ANA, "")  # speech recognition found no words in it
        assert t.call.is_playing() and t.call.source is sentence  # carries on where it was
        await t.saying("First we make a plan.", "Then we follow the plan.", "And then we find the treasure.")
        await t.done()
        assert t.memory.history[-1]["content"] == "".join(PLAN)

    talk(scene, PLAN)


def test_talking_over_the_bot_stops_it_and_it_remembers_what_was_heard():
    async def scene(t):
        await t.says(ANA, "Nova, what's the plan?")
        await t.saying("First we make a plan.", "Then we follow the plan.")
        await t.says(ANA, "Wait, which plan?")
        await t.saying("The secret one, of course.")
        question, answer = t.memory.history[:2]
        assert question["content"] == "Ana: Nova, what's the plan?"
        assert answer["content"] == "First we make a plan. Then we follow the plan. [cut off]"
        assert t.ai.asked[-1] == [question, answer, {"role": "user", "content": "Ana: Wait, which plan?"}]

    talk(scene, PLAN, ["The secret one, of course."])


def test_the_bot_does_not_start_talking_while_you_are():
    async def scene(t):
        await t.says(ANA, "Nova, what's the plan?")
        await t.starts_talking(ANA)  # before the reply is ready
        await asyncio.sleep(0.2)
        assert t.speaker.busy and t.call.source is None  # it has something to say, but waits
        await t.finishes(ANA, "")  # nothing after all
        await t.saying("First we make a plan.")

    talk(scene, PLAN)


def test_adding_to_a_question_gets_one_answer():
    async def scene(t):
        await t.says(ANA, "Nova, what's the weather like?")
        await t.until(lambda: t.ai.asked)
        await t.says(ANA, "In Paris, I mean.")  # it was still thinking
        await t.saying("Paris is sunny today.")
        assert t.ai.last_question == "Ana: Nova, what's the weather like?\nAna: In Paris, I mean."
        await t.done()
        assert len(t.memory.history) == 2 and len(t.ai.asked) == 2

    talk(scene, [60, "It's raining here."], ["Paris is sunny today."])


def test_someone_else_gets_their_answer_afterwards():
    async def scene(t):
        await t.says(ANA, "Tell me a joke.")
        await t.until(lambda: t.ai.asked)
        await t.says(BEN, "What time is it?")
        await t.saying("Why did the chicken cross?")
        assert t.ai.last_question == "Ana: Tell me a joke."
        t.call.end_sentence()
        await t.saying("It is half past nine.")
        assert t.ai.last_question == "Ben: What time is it?"

    talk(scene, [0.1, "Why did the chicken cross?"], ["It is half past nine."], mode="always")


def test_background_chatter_does_not_interrupt_in_wake_mode():
    async def scene(t):
        await t.says(ANA, "Nova, what's the plan?")
        await t.saying("First we make a plan.")
        await t.starts_talking(BEN)
        assert t.call.is_playing()
        await t.finishes(BEN, "Pass me the salt.")
        assert t.call.is_playing() and not t.memory.waiting_for(BEN)

    talk(scene, PLAN)


def test_with_interrupt_off_it_finishes_before_answering():
    async def scene(t):
        t.session.listen_cfg = {**t.session.listen_cfg, "interrupt": False}
        await t.says(ANA, "Nova, what's the plan?")
        await t.saying("First we make a plan.")
        await t.starts_talking(ANA)
        assert t.call.is_playing()
        await t.finishes(ANA, "Wait, which plan?")
        await t.saying("First we make a plan.", "Then we follow the plan.", "And then we find the treasure.")
        t.call.end_sentence()
        await t.saying("The secret one, of course.")
        assert t.memory.history[1]["content"] == "".join(PLAN)

    talk(scene, PLAN, ["The secret one, of course."])


def test_an_apology_is_not_taken_for_someone_elses_answer():
    async def scene(t):
        await t.says(ANA, "Nova, tell me something you shouldn't.")
        await t.says(BEN, "Nova, what time is it?")
        await t.until(lambda: t.call.said and len(t.ai.asked) == 2)
        assert t.call.said == ["Sorry, I don't have an answer for that one."]  # that's for Ana
        await t.says(BEN, "In Tokyo, I mean.")  # it was still thinking about his question
        await t.saying("It's midnight in Tokyo.")
        assert t.ai.last_question == "Ben: Nova, what time is it?\nBen: In Tokyo, I mean."
        assert [m["content"] for m in t.memory.history] == [t.ai.last_question, "It's midnight in Tokyo."]

    talk(scene, [0.1, "[neutral] "], [60, "It's noon."], ["It's midnight in Tokyo."])


def test_a_line_from_say_is_not_taken_for_the_answer():
    async def scene(t):
        await t.says(ANA, "Nova, shall we play something?")
        await t.until(lambda: t.ai.asked)
        await t.session.speak("Dinner is ready!")  # someone uses /say while it's still thinking
        await t.until(lambda: t.call.source)
        await t.finishes(ANA, "Yeah.", brief=True)
        assert not t.memory.pending  # she's only nodding along
        t.call.end_sentence()
        await t.until(lambda: not t.speaker.busy)
        await t.finishes(ANA, "Chess.", brief=True)
        await t.saying("Chess it is.")
        assert t.ai.last_question == "Ana: Nova, shall we play something?\nAna: Chess."

    talk(scene, [60, "Sure."], ["Chess it is."])


def test_answering_promptly_is_not_cutting_it_off():
    async def scene(t):
        await t.says(ANA, "Nova, are you there?")
        await t.saying("I am. Want to play?")
        t.call.play_for(2)  # of 3 s; the last second or so of every sentence is silence
        await t.says(ANA, "Yes, let's play!")
        await t.until(lambda: len(t.ai.asked) == 2)
        assert t.memory.history[1]["content"] == "I am. Want to play?"  # not "[cut off]"

    talk(scene, ["I am. Want to play?"], ["Great, you start."])


def test_switching_to_wake_mode_stops_it_waiting_for_side_chatter():
    async def scene(t):
        t.session._load_character = lambda: None  # keep the pretend voice
        await t.says(ANA, "Nova, what's the plan?")
        await t.saying("First we make a plan.")
        await t.starts_talking(BEN)
        assert t.call.is_paused()
        t.session.update(mode="wake")  # now Ben can't interrupt any more
        assert t.call.is_playing()

    talk(scene, PLAN, mode="always")


def test_the_greeting_waits_for_whoever_ran_join():
    async def scene(t):
        t.session.character.greeting = "Hello everyone!"
        t.session.vc, call = None, t.call

        async def connect(**kw):
            return call

        async def slow_voice(text, mood):  # Ana starts talking before the greeting is ready
            await t.starts_talking(ANA)
            return Clip(text.encode(), seconds=3.0)

        t.session.tts = SimpleNamespace(synth=slow_voice)
        await t.session.join(SimpleNamespace(id=9, name="vc", connect=connect), invited_by=ANA)
        await asyncio.sleep(0.1)
        assert t.session.speaker.busy and not call.is_playing()
        await t.finishes(ANA, "")
        await asyncio.sleep(0.1)
        assert call.is_playing()
        call.sinks[0].cleanup()
        t.session.speaker.close()

    talk(scene)


def test_a_slow_greeting_does_not_take_over_a_conversation():
    async def scene(t):
        t.session.character.greeting = "Hello everyone!"
        t.session.vc, call, voice = None, t.call, t.session.tts.synth

        async def connect(**kw):
            return call

        async def slow_voice(text, mood):
            if text.startswith("Hello"):  # Ben has already asked something by the time it's ready
                await t.says(BEN, "Nova, what's the plan?")
                await t.until(lambda: t.session._turn)
            return await voice(text, mood)

        t.session.tts = SimpleNamespace(synth=slow_voice)
        await t.session.join(SimpleNamespace(id=9, name="vc", connect=connect), invited_by=ANA)
        assert t.session._last_reply_to == {BEN}  # so Ben can still interrupt, and follow up
        call.sinks[0].cleanup()
        t.session.speaker.close()

    talk(scene, PLAN)


def test_the_bot_speaks_up_again_if_nobody_says_they_have_finished():
    async def scene(t):
        t.speaker.max_hold_s = 0.05
        await t.says(ANA, "Nova, what's the plan?")
        await t.saying("First we make a plan.")
        await t.starts_talking(ANA)
        assert t.call.is_paused()
        await t.until(t.call.is_playing)

    talk(scene, PLAN)


# ---- short answers ----------------------------------------------------------


def test_a_quick_no_is_an_answer_if_the_bot_was_talking_with_you():
    async def scene(t):
        await t.says(ANA, "Nova, let's play something.")
        await t.saying("Do you like chess?")
        await t.done()
        await t.finishes(BEN, "Yeah.", brief=True)  # it wasn't talking to him
        assert not t.memory.pending
        await t.finishes(ANA, "No.", brief=True)
        await t.saying("Then how about poker?")
        assert t.ai.last_question == "Ana: No."

    talk(scene, ["Do you like chess?"], ["Then how about poker?"])


def test_nodding_along_does_not_stop_the_bot():
    async def scene(t):
        await t.says(ANA, "Nova, what's the plan?")
        await t.saying("First we make a plan.")
        await t.finishes(ANA, "Yeah.", brief=True)
        assert t.call.is_playing() and not t.memory.pending
        await t.finishes(BEN, "Nova!", brief=True)  # but calling its name always counts
        assert t.memory.waiting_for(BEN)

    talk(scene, PLAN, ["Yes, Ben?"])


def test_a_quick_word_in_always_mode():
    async def scene(t):
        await t.finishes(ANA, "Hi.", brief=True)
        assert not t.memory.pending  # she could be talking to Ben
        t.call.channel.members.pop()
        await t.finishes(ANA, "Hi.", brief=True)
        await t.saying("Hello there, Ana!")  # they're alone now, so it's for the bot

    talk(scene, ["Hello there, Ana!"], mode="always")


# ---- things going wrong -----------------------------------------------------


def test_the_bot_says_so_when_the_ai_fails():
    async def scene(t):
        await t.says(ANA, "Nova, hello?")
        await t.until(lambda: t.call.posted)
        assert "can't think straight" in t.call.said[-1]
        assert "I couldn't answer" in t.call.posted[-1] and "sk-ant" not in t.call.posted[-1]
        assert t.memory.history == []
        t.call.end_sentence()
        await t.says(ANA, "Nova?")
        await t.until(lambda: len(t.ai.asked) == 2 and t.session._reply_task.done())
        assert len(t.call.posted) == 1  # it doesn't nag
        await t.says(ANA, "Nova, are you back?")
        await t.saying("I'm back, sorry about that.")
        assert t.ai.last_question == "Ana: Nova, hello?\nAna: Nova?\nAna: Nova, are you back?"

    broken = [RuntimeError("invalid key sk-ant-secret")]
    talk(scene, broken, broken, ["I'm back, sorry about that."])


def test_the_bot_gives_up_on_an_ai_that_stops_responding():
    async def scene(t):
        await t.says(ANA, "Nova, hello?")
        await t.until(lambda: t.call.posted)
        assert "took too long" in t.call.posted[-1]
        t.call.end_sentence()
        await t.says(ANA, "Nova, how are you?")
        await t.saying("I'm fine, thanks.")

    talk(scene, [60], ["I'm fine, thanks."], timeout_s=0.1)


def test_part_of_a_reply_is_said_before_the_error():
    async def scene(t):
        await t.says(ANA, "Nova, what's the plan?")
        await t.saying("First we make a plan.")
        assert not t.call.posted
        t.call.end_sentence()
        await t.until(lambda: t.call.posted)
        assert t.memory.history[-1]["content"] == "First we make a plan. [cut off]"

    talk(scene, ["First we make a plan. ", "Then we", RuntimeError("connection lost")])


def test_a_broken_voice_is_mentioned_in_the_chat():
    class NoVoice:
        async def synth(self, text, mood="neutral"):
            raise RuntimeError("403")

    async def scene(t):
        await t.says(ANA, "Nova, hello?")
        await t.until(lambda: len(t.call.posted) == 2)
        assert "Hello, Ana!" in t.call.posted[0] and "voice isn't working" in t.call.posted[1]

    talk(scene, ["Hello, Ana!"], tts=NoVoice())


@pytest.mark.parametrize("voice", [True, False])  # False: tts.provider is none
def test_an_empty_reply_is_not_silence(voice):
    async def no_voice(text, mood="neutral"):
        return None

    async def scene(t):
        await t.says(ANA, "Nova, say nothing.")
        await t.until(lambda: t.call.posted and (t.call.said or not voice))
        sorry = "Sorry, I don't have an answer for that one."
        assert t.call.posted == [f"> Ana: Nova, say nothing.\n**Nova:** {sorry}"]
        assert t.call.said == ([sorry] if voice else [])
        assert t.memory.history == []

    talk(scene, ["[neutral] "], tts=None if voice else SimpleNamespace(synth=no_voice))


def test_failed_speech_recognition_is_mentioned_and_does_not_leave_the_bot_paused():
    def broken(audio, name, languages):
        raise ValueError("'english' is not a valid language code")

    async def scene(t):
        await t.says(ANA, "Nova, what's the plan?")
        await t.saying("First we make a plan.")
        t.bot.transcriber.transcribe = broken
        await t.says(ANA, "")
        assert t.call.is_playing() and "speech recognition isn't working" in t.call.posted[-1]

    talk(scene, PLAN)


def test_a_sentence_that_will_not_play_does_not_silence_the_bot(monkeypatch):
    async def scene(t):
        monkeypatch.setattr(discord, "FFmpegPCMAudio", lambda *a, **k: 1 / 0)
        t.speaker.say(Clip(b"x"), "Never heard.")
        await t.speaker.wait_idle()
        monkeypatch.setattr(discord, "FFmpegPCMAudio", Sound)
        t.speaker.say(Clip(b"x"), "Loud and clear.")
        await t.saying("Loud and clear.")

    talk(scene)


def test_a_reply_waits_for_a_dropped_connection(monkeypatch):
    async def scene(t):
        await t.says(ANA, "Nova, what's the plan?")
        await t.saying("First we make a plan.")
        t.call.connected = False
        t.call.end_sentence()
        await asyncio.sleep(0.2)
        assert t.call.source is None and t.speaker.busy
        t.call.connected = True
        await t.saying("Then we follow the plan.")

        monkeypatch.setattr(speaker, "RECONNECT_S", 0.1)  # but it doesn't wait forever
        t.call.connected = False
        t.call.end_sentence()
        await t.until(lambda: not t.speaker.busy)
        assert len(t.call.said) == 2

    talk(scene, PLAN)


def test_joining_again_after_a_lost_connection():
    async def scene(t):
        await t.says(ANA, "Nova, what's the plan?")
        await t.saying("First we make a plan.")
        t.call.connected = False  # someone used "Disconnect" in Discord's own menu
        t.call.end_sentence()
        new_call, tries = FakeCall(), []

        async def connect(**kw):
            await asyncio.sleep(0.2)
            tries.append(1)
            if len(tries) == 1:
                raise asyncio.TimeoutError
            return new_call

        channel = SimpleNamespace(id=9, name="vc", connect=connect)
        with pytest.raises(asyncio.TimeoutError):
            await t.session.join(channel, greet=False)
        assert not t.session.connected
        await t.session.join(channel, greet=False)
        assert t.memory.history[-1]["content"] == "First we make a plan. [cut off]"
        await t.says(ANA, "Nova, are you back?")
        await t.until(lambda: t.session.speaker.spoken == ["Yes, I'm back."])
        assert new_call.source and t.call.source is None  # not carrying on with the old reply
        new_call.sinks[0].cleanup()
        t.session.speaker.close()

    talk(scene, PLAN, ["Yes, I'm back."])


def test_listening_starts_again_after_an_error(monkeypatch):
    monkeypatch.setattr(session, "LISTEN_AGAIN_S", 0.05)

    async def scene(t):
        t.session._listen()
        t.call.listening_stopped(None)  # stopped on purpose: nothing to do
        await asyncio.sleep(0.2)
        assert len(t.call.sinks) == 1

        await t.starts_talking(ANA)
        t.call.connected = False  # the connection has dropped too
        t.call.listening_stopped(RuntimeError("corrupted stream"))
        await t.until(lambda: not t.session._talkers)  # it can't hear her finish any more
        await asyncio.sleep(0.2)
        assert len(t.call.sinks) == 1

        listen, tries = t.call.listen, []

        def fails_at_first(sink, after=None):
            tries.append(sink)
            if len(tries) == 1:
                raise discord.ClientException("Not connected to voice.")
            listen(sink, after)

        t.call.listen, t.call.connected = fails_at_first, True
        await t.until(lambda: len(t.call.sinks) == 2)
        await asyncio.sleep(0.2)
        assert len(tries) == 2 and tries[0]._stop.is_set()
        for sink in t.call.sinks:
            sink.cleanup()

    talk(scene)


def test_a_dropped_reply_stays_dropped_on_older_pythons():
    # Up to version 3.11, Python can lose track of a task being cancelled if
    # what it was waiting for is finished at that very moment.
    async def scene(t):
        async def stream(system, messages):
            yield "It's noon."
            t.ai.asked.append(messages)
            try:
                await asyncio.sleep(60)
            except asyncio.CancelledError:
                return

        t.ai.stream = stream
        await t.says(ANA, "Nova, what time is it?")
        await t.until(lambda: t.ai.asked)
        reply = t.session._reply_task
        t.session.stop_talking()
        await asyncio.wait([reply])
        assert not t.call.said and not t.call.posted and not t.memory.history

    talk(scene)


# ---- opting out, and /stop --------------------------------------------------


@pytest.mark.parametrize("who", [ANA, None])  # /optout, and /listen off
def test_opting_out_applies_to_the_sentence_being_said(who):
    async def scene(t):
        t.session._listen()
        [sink] = t.call.sinks
        heard = []
        t.bot.transcriber.transcribe = lambda *a: heard.append(a) or "Nova, this is private"
        ana = SimpleNamespace(id=ANA, bot=False)
        for _ in range(30):
            sink.write(ana, SimpleNamespace(pcm=LOUD))
        await asyncio.sleep(0)
        assert t.session._talkers[ANA] == 1
        t.opted_in.discard(ANA)
        t.session.stop_hearing(who)
        await asyncio.sleep(1)  # longer than the pause that ends a sentence
        assert not heard and not t.ai.asked and not t.session._talkers
        sink.cleanup()

    talk(scene)


@pytest.mark.parametrize("who", [ANA, None])
def test_opting_back_in_only_counts_from_then_on(who):
    async def scene(t):
        heard = []
        t.bot.transcriber.transcribe = lambda *a: heard.append(a[0]) or ""
        t.session._listen()
        [sink] = t.call.sinks
        ana = SimpleNamespace(id=ANA, bot=False)
        for _ in range(30):
            sink.write(ana, SimpleNamespace(pcm=LOUD))
        t.session.stop_hearing(who)  # she opts out and straight back in, without pausing for breath
        await asyncio.sleep(0.05)
        for _ in range(40):
            sink.write(ana, SimpleNamespace(pcm=LOUD))
        await t.until(lambda: heard)
        assert len(heard) == 1 and len(heard[0]) == len(audio.discord_to_whisper(LOUD * 40))
        sink.cleanup()

    talk(scene)


@pytest.mark.parametrize("who", [ANA, None])
def test_opting_out_applies_to_words_waiting_to_be_recognised(who):
    async def scene(t):
        heard, busy = [], threading.Event()
        t.bot.transcriber.transcribe = lambda *a: heard.append(a) or "Nova, this is private"
        with ThreadPoolExecutor(1) as t.bot.stt_executor:
            t.bot.stt_executor.submit(busy.wait, 5)  # it's still working on what someone else said
            sentence = asyncio.create_task(t.says(ANA, ""))
            await asyncio.sleep(0.05)
            t.session.stop_hearing(who)  # even if she's back in by the time it's her turn
            busy.set()
            await sentence
        assert not heard and not t.memory.pending and not t.ai.asked

    talk(scene)


def test_an_unanswered_question_is_forgotten_after_opting_out():
    async def scene(t):
        await t.says(ANA, "Nova, this is private")
        await t.until(lambda: t.ai.asked)
        t.opted_in.discard(ANA)
        t.session.stop_hearing(ANA)
        await t.until(lambda: t.call.posted)  # "I couldn't answer". Normally the question would be kept
        assert not t.memory.pending

    talk(scene, [0.1, RuntimeError("overloaded")])


@pytest.mark.parametrize("come_back", [True, False])
def test_leaving_applies_to_words_already_on_their_way(come_back):
    async def scene(t):
        new_call = FakeCall()

        async def connect(**kw):
            return new_call

        def slowly(audio, name, languages):
            time.sleep(0.2)
            return "Nova, what's the plan?"

        t.bot.transcriber.transcribe = slowly
        sentence = asyncio.create_task(t.says(ANA, ""))
        await asyncio.sleep(0.05)
        before = Utterance(ANA, bytes(3840), time.monotonic())
        await asyncio.sleep(0.05)
        await t.session.leave()
        if come_back:
            t.session.listen_cfg = {**t.session.listen_cfg, "max_utterance_s": 100}
            await t.session.join(SimpleNamespace(id=9, name="vc", connect=connect), greet=False)
            assert t.session.speaker.max_hold_s > 100  # it lets people finish, however long that may be
        await sentence
        await t.session._on_utterance(before)  # this one ended just as the bot left
        if not come_back:  # and this one came after, if the voice library somehow kept listening
            await t.finishes(ANA, "Nova, are you still there?")
        assert not t.memory.pending and not t.ai.asked
        if come_back:
            new_call.sinks[0].cleanup()
            t.session.speaker.close()

    talk(scene)


def test_opting_out_applies_to_words_already_on_their_way():
    async def scene(t):
        def opted_out_meanwhile(audio, name, languages):
            t.opted_in.discard(ANA)
            return "Nova, this is private"

        t.bot.transcriber.transcribe = opted_out_meanwhile
        await t.says(ANA, "")
        assert not t.memory.pending and not t.ai.asked

        t.opted_in.add(ANA)
        t.memory.hear("Ana", "just chatting", addressed=False, user_id=ANA)
        t.memory.hear("Ben", "me too", addressed=False, user_id=BEN)
        t.session.stop_hearing(ANA)
        assert [line.name for line in t.memory.pending] == ["Ben"]

    talk(scene)


def test_stop_drops_everything_it_was_going_to_say():
    async def scene(t):
        await t.says(ANA, "Nova, what's the plan?")
        await t.saying("First we make a plan.")
        await t.says(BEN, "Nova, and what about me?")
        t.session.stop_talking()
        await asyncio.sleep(0.2)
        assert t.call.source is None and len(t.ai.asked) == 1
        await t.says(BEN, "Nova, hello?")
        await t.saying("Hello, Ben!")
        # The question from before is only background now.
        assert t.ai.last_question == "(overheard) Ben: Nova, and what about me?\nBen: Nova, hello?"

    talk(scene, PLAN, ["Hello, Ben!"])


# ---- memory -----------------------------------------------------------------


def test_typing_and_talking_at_once_keeps_the_memory_in_order():
    async def scene(t):
        await t.says(ANA, "Nova, tell me a joke.")
        await t.saying("Why did the chicken cross?")
        await t.says(BEN, "Nova, what time is it?")  # answered after the joke
        assert await t.session.text_reply("Cy", "hi nova") == "Hi Cy!"  # and Cy types meanwhile
        assert t.ai.last_question == "Cy: hi nova"
        t.call.end_sentence()
        await t.saying("It is half past nine.")
        await t.done()
        for request in t.ai.asked:
            assert [m["role"] for m in request] == (["user", "assistant"] * 5)[:len(request)]
            assert request[-1]["role"] == "user"
        assert [m["content"] for m in t.memory.history] == [
            "Ana: Nova, tell me a joke.", "Why did the chicken cross?", "Cy: hi nova", "Hi Cy!",
            "Ben: Nova, what time is it?", "It is half past nine."]

    talk(scene, ["Why did the chicken cross?"], ["Hi Cy!"], ["It is half past nine."])


def test_a_failed_typed_message_is_not_remembered():
    async def scene(t):
        t.memory.hear("Ben", "lovely weather", addressed=False, user_id=BEN)
        with pytest.raises(RuntimeError):
            await t.session.text_reply("Cy", "hi nova")
        assert [str(line) for line in t.memory.pending] == ["(overheard) Ben: lovely weather"]
        assert t.memory.history == []

    talk(scene, [RuntimeError("no credit")])


def test_a_long_transcript_keeps_the_bots_answer():
    async def scene(t):
        heard = "\n".join(f"(overheard) Ana: {n} " + "blah " * 20 for n in range(20))
        await t.session._post_transcript(heard, "Here is my answer.")
        [post] = t.call.posted
        assert len(post) <= 2000 and post.endswith("**Nova:** Here is my answer.")
        assert post.startswith("> ...\n") and "Ana: 19 blah" in post  # the oldest lines were left out
        await t.session._post_transcript("Ana: hi", "x" * 3000)
        assert len(t.call.posted[-1]) <= 2000

    talk(scene)
