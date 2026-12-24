"""The bot's time in a voice channel on one server.

This is where everything comes together:
hear someone -> turn it into text -> decide whether to answer ->
ask the AI for a reply -> speak it sentence by sentence.

Each Discord server gets its own session, with its own conversation memory
and its own settings (languages, mode, character, voice), chosen with /setup.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections import Counter
from typing import TYPE_CHECKING, AsyncIterator, Coroutine, Dict, Optional

import discord

from . import audio
from .config import TEXT_RULES, Character, load_character, voice_rules
from .conversation import Conversation, Turn
from .dave_recv import DaveVoiceRecvClient
from .listener import KikomiSink, Utterance, UtteranceCollector
from .llm import explain, with_time_limit
from .speaker import Speaker
from .servers import ServerSettings
from .tts import TTS, Clip, make_tts
from .speech_text import SentenceSplitter, clean_for_speech, strip_moods, take_mood

if TYPE_CHECKING:
    from .bot import KikomiBot

log = logging.getLogger(__name__)

# Skip a sentence if the voice service takes longer than this to say it (it
# normally needs a second or two).
VOICE_TIMEOUT_S = 20
# If listening stops because of an error, how often to try starting it again.
LISTEN_AGAIN_S = 1
# When something isn't working, how long before the bot says so again, out loud
# and in the chat.
SAY_AGAIN_S, POST_AGAIN_S = 60, 300


class GuildSession:
    def __init__(self, bot: "KikomiBot", guild: discord.Guild) -> None:
        self.bot = bot
        self.guild = guild  # the Discord server
        cfg = bot.cfg
        self.listen_cfg = cfg["listening"]
        self.settings: ServerSettings = bot.servers.get(guild.id)  # this server's own choices
        self.character: Character
        self.tts: TTS
        self._load_character()
        self.conversation = Conversation(max_turns=cfg["memory"]["max_turns"])
        self.vc: Optional[DaveVoiceRecvClient] = None  # the voice connection, while in a channel
        self.speaker: Optional[Speaker] = None
        self._collector: Optional[UtteranceCollector] = None  # what people are in the middle of saying
        self._talkers: Counter[int] = Counter()  # who is talking right now
        self._stopped_hearing: Dict[Optional[int], float] = {}  # when, per person (None: everyone)
        self._turn: Optional[Turn] = None  # what the bot is answering right now
        self._reply_task: Optional[asyncio.Task] = None  # the reply currently being written/spoken
        self._reply_again = False  # someone spoke to the bot while it was already replying
        self._last_reply_at = 0.0  # when the bot last finished talking
        self._last_reply_to: set[int] = set()  # who the bot is answering, or last answered
        self._names: Dict[int, str] = {}  # remembered display names, in case someone leaves
        self.listening = True  # /listen off pauses hearing without leaving
        self._voice_failed = False  # did the voice service fail the last time we used it?
        self._told: Dict[str, Dict[str, float]] = {}  # problems we've told people about, and when
        self._errands: set[asyncio.Task] = set()  # work that carries on if a reply is cut off

    # ---- joining and leaving ------------------------------------------------

    @property
    def connected(self) -> bool:
        return bool(self.vc and self.vc.is_connected())

    async def join(self, channel: discord.VoiceChannel | discord.StageChannel, greet: bool = True,
                   invited_by: Optional[int] = None) -> None:
        """Join a voice channel and start listening (and say hello, unless ``greet`` is False).

        ``invited_by`` is whoever ran /join. The greeting counts as a reply to
        them, so they can answer it without saying the character's name.
        """
        if self.connected and self.vc.channel.id == channel.id:
            return  # already there
        await self.leave()  # also if the last connection was lost, to tidy up what's left of it
        self.vc = await channel.connect(cls=DaveVoiceRecvClient, self_deaf=False)
        self.speaker = Speaker(lambda: self.vc, volume=self.bot.cfg["playback"]["volume"],
                               max_hold_s=self.listen_cfg["max_utterance_s"] + 15)
        try:
            self._listen()
        except Exception:
            await self.leave()  # don't sit in the channel unable to hear
            raise
        log.info("Joined %s / %s", self.guild.name, channel.name)
        if greet and self.character.greeting:
            await self.speak(self.character.greeting)
            if invited_by is not None and not self._turn:  # nobody has asked anything in the meantime
                self._last_reply_to = {invited_by}
                self._last_reply_at = time.monotonic()
                self._give_way()  # who can interrupt has just changed

    async def rejoin(self, channel: discord.VoiceChannel | discord.StageChannel) -> None:
        """Leave and join again with a fresh voice connection, keeping the
        conversation. Useful when the connection gets stuck."""
        await self.leave()
        await self.join(channel, greet=False)

    async def leave(self) -> None:
        """Stop talking and listening, and leave the voice channel."""
        self._cut_off(answer_later=False)
        self.stop_hearing()
        self._collector = None
        if self.speaker:
            self.speaker.close()
            self.speaker = None
        vc, self.vc = self.vc, None
        if vc:
            try:
                vc.stop_listening()
            except Exception:
                pass  # we're leaving anyway
            await vc.disconnect(force=True)

    # ---- this server's settings --------------------------------------------

    @property
    def mode(self) -> str:
        """Either "wake" (answer when the character's name is said) or "always" (answer everything)."""
        return self.settings.mode

    def _load_character(self) -> None:
        """Load this server's character, with the voice picked for it by /voice, if any."""
        self.character = load_character(self.settings.character)
        self.character.voice = {**self.character.voice, **self.settings.voices.get(self.character.key, {})}
        if self.settings.name:
            self.character = self.character.renamed(self.settings.name)
        self.tts = make_tts(self.bot.cfg["tts"], self.character.voice, self.character.moods)

    async def sync_nickname(self) -> Optional[str]:
        """Show the character's name (e.g. "Luna") as the bot's nickname on this
        server, so people see the name they chose. Returns a note for the person
        who changed it if the bot isn't allowed to, otherwise None."""
        me = getattr(self.guild, "me", None)
        if me is None or me.display_name == self.character.name:
            return None
        try:
            await me.edit(nick=self.character.name)
            log.info("[%s] Nickname is now %s", self.guild.name, self.character.name)
        except discord.Forbidden:
            return ("I couldn't change my nickname to match: give me the **Change Nickname** permission "
                    "(Server Settings \u2192 Roles), then set the name again.")
        except discord.HTTPException as e:
            log.warning("Couldn't change nickname on %s: %s", self.guild.name, e)
        return None

    def update(self, **changes) -> None:
        """Change some of this server's settings and save them. Switching
        character starts a fresh conversation."""
        new_character = "character" in changes and changes["character"] != self.settings.character
        for key, value in changes.items():
            setattr(self.settings, key, value)
        self.bot.servers.save(self.guild.id, self.settings)
        self._load_character()
        if new_character:
            self.conversation.reset()
        self._give_way()  # the mode decides who can interrupt

    # ---- hearing ------------------------------------------------------------

    def _listen(self) -> None:
        """Start hearing people."""
        loop = asyncio.get_running_loop()
        vc, lc = self.vc, self.listen_cfg
        self._talkers.clear()
        self._give_way()
        self._collector = UtteranceCollector(
            silence_ms=lc["silence_ms"],
            min_speech_ms=lc["min_speech_ms"],
            min_answer_ms=lc["min_answer_ms"],
            max_utterance_s=lc["max_utterance_s"],
            volume_threshold=lc["volume_threshold"],
        )
        # The listener works on background threads. These two lines hand its
        # news ("someone started talking", "here's a finished sentence") back
        # to the bot's main loop, where the rest of the code runs.
        sink = KikomiSink(
            self._collector,
            allowed=self._allowed,
            on_speech_start=lambda uid: loop.call_soon_threadsafe(self._on_speech_start, uid),
            on_utterance=lambda u: asyncio.run_coroutine_threadsafe(self._on_utterance(u), loop),
        )

        def stopped(error: Optional[Exception]) -> None:
            # The voice library stops listening for good after any error it
            # didn't expect. Without this, the bot would stay in the channel
            # hearing nothing until someone ran /rejoin.
            if error:
                asyncio.run_coroutine_threadsafe(self._listen_again(vc), loop)

        try:
            vc.listen(sink, after=stopped)
        except Exception:
            sink.cleanup()
            raise

    async def _listen_again(self, vc: DaveVoiceRecvClient) -> None:
        """Listening stopped because of an error, so start again. If the
        connection has dropped too, that has to wait until it's back."""
        if self.vc is vc:
            self._talkers.clear()  # we won't hear them finish
            self._give_way()
        while self.vc is vc:  # until we've left
            await asyncio.sleep(LISTEN_AGAIN_S)
            if self.vc is vc and self.connected:
                log.warning("Listening stopped because of an error; starting again")
                try:
                    return self._listen()
                except Exception:
                    log.exception("Couldn't start listening again")

    def stop_hearing(self, user_id: Optional[int] = None) -> None:
        """Forget what this person (or, with no ID, everyone) has said that we
        haven't dealt with yet, so /optout and /listen off take effect at once."""
        self._stopped_hearing[user_id] = time.monotonic()
        if self._collector:
            self._collector.drop(user_id)
        if user_id is None:
            self._talkers.clear()
        else:
            self._talkers.pop(user_id, None)
            self.conversation.forget(user_id)
        self._give_way()

    def _allowed(self, user_id: int) -> bool:
        """Should we listen to this person? Only if listening isn't paused, and
        they haven't asked us not to (see consent.py)."""
        return self.listening and self.bot.consent.allowed(self.guild.id, user_id)

    def _may_use(self, utterance: Utterance) -> bool:
        """Can we still use this sentence? Not once we've left the channel, or
        if we've stopped hearing this person since they started saying it. That
        also goes if we've come back, or they've opted back in, in the meantime."""
        if not self.vc:
            return False
        stopped = max(self._stopped_hearing.get(who, 0.0) for who in (utterance.user_id, None))
        return utterance.started >= stopped and self._allowed(utterance.user_id)

    def _name(self, user_id: int) -> str:
        """The person's server nickname, as the AI will see it."""
        member = self.guild.get_member(user_id)
        name = member.display_name if member else self._names.get(user_id, f"User {user_id}")
        self._names[user_id] = name
        return name

    def _on_speech_start(self, user_id: int) -> None:
        """Someone started talking. If they're talking over the bot, it goes
        quiet and lets them finish, just like a person would. Whether it then
        carries on depends on what they said (see _on_words)."""
        if self._allowed(user_id):
            self._talkers[user_id] += 1
            self._give_way()

    def _on_speech_end(self, user_id: int) -> None:
        """They've finished, and we've dealt with what they said."""
        self._talkers[user_id] -= 1
        if self._talkers[user_id] <= 0:
            del self._talkers[user_id]
        self._give_way()

    def _give_way(self) -> None:
        """Keep the bot quiet while someone who can interrupt it is talking."""
        if not self.speaker:
            return
        if self.listen_cfg["interrupt"] and any(map(self._can_interrupt, self._talkers)):
            self.speaker.hold()
        else:
            self.speaker.carry_on()

    def _can_interrupt(self, user_id: int) -> bool:
        """In wake mode only the person being answered can interrupt, so other
        people chatting in the background don't cut the bot off."""
        return self.mode == "always" or self._answered_lately(user_id, time.monotonic())

    def _answered_lately(self, user_id: int, when: float) -> bool:
        """Is the bot answering this person, or did it finish doing so only a
        little while ago (followup_seconds)?"""
        if user_id not in self._last_reply_to:
            return False
        return self._turn is not None or when - self._last_reply_at < self.listen_cfg["followup_seconds"]

    async def _on_utterance(self, utterance: Utterance) -> None:
        """Someone finished a sentence: write it down, and act on it."""
        try:
            text = await self._transcribe(utterance)
            if text and self._may_use(utterance):  # that took a moment, so check again
                self._on_words(utterance, text)
        except Exception:
            log.exception("Couldn't deal with what someone said")
        finally:
            if not utterance.brief:  # brief sounds were never reported as someone talking
                self._on_speech_end(utterance.user_id)

    async def _transcribe(self, utterance: Utterance) -> str:
        """Turn someone's sentence into text. Returns "" if it was just noise."""

        def work() -> str:
            # Sentences wait in line, so check now that it's this one's turn.
            if not self._may_use(utterance):
                return ""
            return self.bot.transcriber.transcribe(
                audio.discord_to_whisper(utterance.pcm), self.character.name, self.settings.languages)

        started = time.monotonic()
        try:
            # Speech recognition takes a moment, so it runs on its own thread
            # while the bot keeps doing everything else.
            text = await asyncio.get_running_loop().run_in_executor(self.bot.stt_executor, work)
        except Exception:
            log.exception("Speech recognition failed")
            await self._tell("hearing", "I can't make out what anyone says: speech recognition isn't working.")
            return ""
        self._told.pop("hearing", None)
        if text and self._may_use(utterance):
            log.info("[%s] %s: %s (%.1fs of audio, %.2fs to transcribe)", self.guild.name,
                     self._name(utterance.user_id), text, len(utterance.pcm) / audio.BYTES_PER_MS / 1000,
                     time.monotonic() - started)
        return text

    def _on_words(self, utterance: Utterance, text: str) -> None:
        """Decide what to do about something that was said, and do it."""
        user_id = utterance.user_id
        answer = self._should_answer(user_id, text, utterance.started)
        if utterance.brief and not self.character.addressed_in(text):
            # A quick "yeah" or "no" is an answer if the bot was just talking
            # with them. While it's still talking they're only nodding along,
            # and from anyone else it's side chatter.
            expected = (self.conversation.waiting_for(user_id) or self._answered_lately(user_id, utterance.started)
                        or self._alone_with(user_id))
            if not (answer and expected) or self._is_talking():
                return
        if answer and self.listen_cfg["interrupt"] and self._can_interrupt(user_id):
            # They talked over the bot, so drop the rest of what it was saying.
            # If it hasn't said anything yet, that only makes sense for the
            # person it's answering: they were adding something, and both parts
            # get one answer. Anyone else gets theirs after this one.
            if self._has_spoken() or (self._turn and user_id in self._last_reply_to):
                log.info("Stopped the reply: %s had more to say", self._name(user_id))
                self._cut_off(answer_later=True)
        self.conversation.hear(self._name(user_id), text, addressed=answer, user_id=user_id)
        if answer:
            self._start_reply()
        else:
            log.info("Not answering %s: no wake word, and not a follow-up", self._name(user_id))

    def _should_answer(self, user_id: int, text: str, spoke_at: float) -> bool:
        """Decide whether this sentence is meant for the bot.

        ``spoke_at`` is when the person *started* the sentence. That's what
        counts for follow-ups: a long answer that started in time still counts,
        even though it finishes after the window closes.
        """
        if self.mode == "always":
            return True
        if self.character.addressed_in(text):
            return True  # they said the character's name
        # While it's answering someone, and for a little while afterwards, they
        # don't need to say the name again. That way a back-and-forth feels natural.
        return self.conversation.waiting_for(user_id) or self._answered_lately(user_id, spoke_at)

    def _alone_with(self, user_id: int) -> bool:
        """Is this the only person in the channel?"""
        people = [m.id for m in self.vc.channel.members if not m.bot] if self.vc else []
        return people == [user_id]

    # ---- replying -----------------------------------------------------------

    def _has_spoken(self) -> bool:
        """Have people heard any of the reply? (Or if there isn't one, of a
        fixed line like the greeting.)"""
        if not self.speaker:
            return False
        return bool(self.speaker.spoken) if self._turn else self.speaker.talking

    def _is_talking(self) -> bool:
        """Is the bot part-way through saying something? Not if it's still
        thinking, or if only the tail end is left."""
        if not self.speaker:
            return False
        if self._turn and self.speaker.spoken:
            return not (self._turn.answer and self.speaker.nearly_done)
        return self.speaker.talking and not self.speaker.nearly_done

    def stop_talking(self) -> None:
        """Stop talking right away and drop the rest of the reply, along with
        anything else the bot was going to answer (/stop)."""
        self._cut_off(answer_later=False)

    def _cut_off(self, answer_later: bool) -> None:
        """Stop talking, and drop the reply being written or spoken. If nobody
        had heard any of it yet, ``answer_later`` is whether what they asked
        still needs an answer."""
        turn, self._turn = self._turn, None
        if turn:
            if self.speaker and self.speaker.spoken:
                self._last_reply_at = time.monotonic()
            self._remember_heard(turn, answer_later)
        if not answer_later:
            self.conversation.set_aside()
        if self.speaker:
            self.speaker.stop()
        task, self._reply_task = self._reply_task, None
        if task and not task.done():
            task.cancel()
        self._reply_again = False

    def _remember_heard(self, turn: Turn, answer_later: bool) -> None:
        """The reply ended early: remember only the part people heard, so the
        AI knows it was cut off."""
        said = " ".join(self.speaker.spoken) if self.speaker else ""
        if not said:
            self._put_back(turn, waiting=answer_later)
        elif not (turn.answer and self.speaker.nearly_done):
            self.conversation.reply(turn, f"{said} [cut off]")

    def _put_back(self, turn: Turn, waiting: bool) -> None:
        """This got no answer, so keep what people said to go with the next
        thing the bot answers. (Not from anyone who has opted out since.)"""
        turn.lines = [line for line in turn.lines if line.user_id is None or self._allowed(line.user_id)]
        self.conversation.unanswered(turn, waiting)

    def _start_reply(self) -> None:
        if self._reply_task and not self._reply_task.done():
            # Already replying: finish that first, then answer what was just said.
            self._reply_again = True
            return
        self._reply_task = asyncio.create_task(self._reply_loop())

    async def _reply_loop(self) -> None:
        """Reply, and keep going for as long as people said more in the meantime."""
        again = True
        while again and self._reply_task is asyncio.current_task():
            self._reply_again = False
            await self._reply_once()
            again = self._reply_again

    async def _reply_once(self) -> None:
        """Answer what people have said since the last reply."""
        turn = self.conversation.take_turn()
        if not turn:
            return  # nobody is waiting for an answer any more
        self._turn = turn
        self._last_reply_to = turn.askers or self._last_reply_to
        if self.speaker:
            self.speaker.spoken = []
        self._give_way()  # who can interrupt has just changed
        voices: list[asyncio.Task] = []  # one per sentence being turned into speech
        problem: Optional[Exception] = None
        try:
            await self._write_and_speak(turn, voices)
        except Exception as e:
            log.exception("Couldn't answer")
            problem = e
        finally:
            for task in voices:
                task.cancel()  # the finished ones don't mind
        if self._turn is not turn:
            return  # it was cut off, and _cut_off has dealt with it
        if problem:
            self._remember_heard(turn, answer_later=False)
        self._turn = None
        # The follow-up window (see _answered_lately) starts when the bot stops talking.
        self._last_reply_at = time.monotonic()
        if problem:
            await self._finish_anyway(self._tell(
                "thinking", f"I couldn't answer: {explain(problem)}.",
                aloud="Sorry, I can't think straight right now. Try me again in a minute."))

    async def _write_and_speak(self, turn: Turn, voices: list[asyncio.Task]) -> None:
        """Write one reply with the AI and speak it.

        Speed matters in a voice chat, so this overlaps the steps. As soon as
        the AI finishes its first sentence, we start turning it into speech and
        playing it, while the AI carries on writing the next sentence.
        """
        splitter = SentenceSplitter()
        full: list[str] = []  # the whole reply, piece by piece
        mood = "neutral"  # the AI sets this with tags like [happy]; it lasts until the next tag
        voiced = 0  # how many sentences the voice service managed to say

        async def speak_in_order(sentence: str, mood: str, previous: Optional[asyncio.Task]) -> None:
            nonlocal voiced
            clip = await self._synth(sentence, mood)
            # Several sentences are voiced at the same time, and a short one can
            # finish before a longer one ahead of it. Wait for the one before,
            # so they're played in the right order.
            if previous:
                await previous
            if clip and self.speaker and self._turn is turn:  # not if it's been cut off since
                self.speaker.say(clip, sentence)
                voiced += 1

        def queue(sentence: str) -> None:
            nonlocal mood
            sentence, mood = take_mood(sentence, self.character.moods, mood)
            spoken = clean_for_speech(sentence)
            if spoken:
                prev = voices[-1] if voices else None
                voices.append(asyncio.create_task(speak_in_order(spoken, mood, prev)))

        problem: Optional[Exception] = None
        try:
            async for chunk in self._ask_ai(turn, voice=True):
                if self._turn is not turn:
                    return  # it's been cut off
                full.append(chunk)
                for sentence in splitter.feed(chunk):
                    queue(sentence)
            for sentence in splitter.flush():
                queue(sentence)
        except Exception as e:
            problem = e  # first say whatever it did manage to write
        if voices:
            await voices[-1]
        if self.speaker:
            await self.speaker.wait_until_heard()
        if self._turn is not turn:
            return  # it's been cut off (Python 3.11 and older can miss that if it happens just as the AI finishes)
        if problem:
            if self.speaker:
                await self.speaker.wait_idle()
            raise problem
        self._told.pop("thinking", None)  # it's working (again)

        reply = "".join(full).strip()
        shown = strip_moods(reply, self.character.moods)
        log.info("[%s] %s: %s", self.guild.name, self.character.name, reply)
        if not shown:
            # The AI declined, or came up with nothing. The question isn't kept,
            # or the AI might decline everything that comes after it too.
            sorry = "Sorry, I don't have an answer for that one."
            await self.speak(sorry, "neutral")
            await self._finish_anyway(self._post_transcript(turn.text, sorry))
            return
        # It's remembered with its mood tags, so the AI keeps using them. People see it without.
        self.conversation.reply(turn, reply)
        await self._finish_anyway(self._post_transcript(turn.text, shown))
        if voices and not voiced:
            await self._tell_voice_failed()
        if self.speaker:
            await self.speaker.wait_idle()

    def _finish_anyway(self, work: Coroutine) -> asyncio.Future:
        """Do something that should be finished even if the reply it belongs to
        gets cut off half-way."""
        task = asyncio.create_task(work)
        self._errands.add(task)  # asyncio can lose track of a task that nobody is holding on to
        task.add_done_callback(self._errands.discard)
        return asyncio.shield(task)

    def _ask_ai(self, turn: Turn, voice: bool) -> AsyncIterator[str]:
        """The AI's reply to this turn, a few words at a time."""
        reply = self.bot.llm.stream(self.system_prompt(voice), turn.messages)
        return with_time_limit(reply, self.bot.cfg["llm"]["timeout_s"])

    async def _synth(self, text: str, mood: str = "neutral") -> Optional[Clip]:
        """Turn text into speech in the given mood, logging (not crashing) if the
        voice service fails."""
        try:
            clip = await asyncio.wait_for(self.tts.synth(text, mood), VOICE_TIMEOUT_S)
        except Exception as e:
            log.warning("TTS failed for %r: %s", text[:40], str(e) or type(e).__name__)
            self._voice_failed = True
            return None
        self._voice_failed = False
        if clip:
            self._told.pop("talking", None)
        return clip

    async def _tell(self, trouble: str, message: str, aloud: str = "") -> None:
        """Tell people in the call that something isn't working, instead of
        just going quiet. It doesn't nag: until it works again, it's only
        repeated every so often (see SAY_AGAIN_S)."""
        told, now = self._told.setdefault(trouble, {}), time.monotonic()

        def due(what: str, every_s: float) -> bool:
            if now - told.get(what, float("-inf")) < every_s:
                return False
            told[what] = now
            return True

        if aloud and due("aloud", SAY_AGAIN_S):
            await self.speak(aloud, "neutral")
        if self.vc and due(message, POST_AGAIN_S):
            try:
                await self.vc.channel.send(f"\u26a0\ufe0f {message}",
                                           allowed_mentions=discord.AllowedMentions.none())
            except Exception as e:  # e.g. the bot isn't allowed to write there
                log.warning("Couldn't post in the voice channel's chat: %s", e)

    async def _tell_voice_failed(self) -> None:
        if self._voice_failed:  # not when the voice is switched off in config.yaml
            await self._tell("talking", "My voice isn't working right now, so I can't say anything out loud.")

    async def speak(self, text: str, mood: str = "happy") -> None:
        """Say a fixed line, like the greeting. It isn't part of any reply, so
        it's not remembered."""
        words = clean_for_speech(text)
        clip = await self._synth(words, mood) if words else None
        if clip and self.speaker:
            self.speaker.say(clip)
        elif words and not clip:
            await self._tell_voice_failed()

    def system_prompt(self, voice: bool) -> str:
        """The instructions for the AI: the character's personality, plus rules
        for speaking out loud (voice) or writing (text chat)."""
        rules = voice_rules(self.character.moods) if voice else TEXT_RULES
        return f"{self.character.persona}\n\n{rules}"

    def transcript_destination(self):
        """Where transcripts go: the channel picked with /transcripts, or else
        the voice channel's own text chat. None if there's nowhere to post."""
        if self.settings.transcript_channel:
            channel = self.guild.get_channel(self.settings.transcript_channel)
            if channel:
                return channel
            log.warning("The transcript channel was deleted; posting in the voice channel's chat instead")
        return self.vc.channel if self.vc else None

    async def _post_transcript(self, heard: str, reply: str) -> None:
        """Post what the bot heard and said, so everyone can see exactly what it
        understood. It goes to the voice channel's text chat, or to the channel
        picked with /transcripts."""
        destination = self.transcript_destination()
        if not (self.settings.transcripts and destination and reply):
            return
        # Discord allows 2,000 characters. If it's too long, leave out the oldest
        # things people said rather than the bot's answer.
        answer = f"**{self.character.name}:** {reply}"[:2000]
        lines = [f"> {line}" for line in heard.splitlines()]
        if len("\n".join([*lines, answer])) > 2000:
            while lines and len("\n".join(["> ...", *lines, answer])) > 2000:
                lines.pop(0)
            if len(answer) < 1990:
                lines.insert(0, "> ...")
        try:
            await destination.send(
                "\n".join([*lines, answer]),
                allowed_mentions=discord.AllowedMentions.none(),  # never ping anyone
            )
        except Exception as e:  # e.g. the bot isn't allowed to write there
            log.warning("Couldn't post transcript: %s", e)

    # ---- text chat ----------------------------------------------------------

    async def text_reply(self, author: str, text: str) -> str:
        """Reply to an @mention in a text channel. It shares the same memory as
        voice, so you can mix talking and typing."""
        turn = self.conversation.take_typed(author, text)
        try:
            reply = "".join([chunk async for chunk in self._ask_ai(turn, voice=False)]).strip()
        except BaseException:
            self._put_back(turn, waiting=False)
            raise
        self.conversation.reply(turn, reply)
        return strip_moods(reply, self.character.moods)
