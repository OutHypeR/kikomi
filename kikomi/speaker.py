"""Plays the character's voice in the voice channel.

Sentences are spoken one after another, in the order they were queued. When
someone talks over the bot it pauses, and then either carries on where it was
or drops the rest, depending on what they said.
"""

from __future__ import annotations

import asyncio
import logging
import os
import tempfile
from typing import Callable, Optional, Tuple

import discord

from .tts import Clip

log = logging.getLogger(__name__)

# The voice leaves about a second of silence after every sentence (0.8 to 1.4 s).
# With no more than this left of the last one, people have heard what it says.
TAIL_S = 1.5

# When the voice connection drops, it's usually back within seconds. This is how
# long the bot waits for it before giving up on what it was going to say.
RECONNECT_S = 20


class _Sound(discord.PCMVolumeTransformer):
    """A sentence being played, which counts how much of it has been played."""

    played = 0.0  # seconds

    def read(self) -> bytes:
        data = super().read()
        if data:
            self.played += 0.02  # Discord plays sound in pieces of 20 ms
        return data


class Speaker:
    def __init__(self, voice_client: Callable[[], Optional[discord.VoiceClient]], volume: float = 1.0,
                 max_hold_s: float = 45.0) -> None:
        self._vc = voice_client  # a function returning the current voice connection
        self.volume = volume  # 1.0 is normal volume
        self.max_hold_s = max_hold_s  # the longest the bot waits for someone else to finish (see hold)
        self._queue: "asyncio.Queue[Tuple[Clip, str]]" = asyncio.Queue()  # waiting to play (see say)
        self._current: Optional[Tuple[Clip, str]] = None  # the one being played, or next in line while holding
        self._sound: Optional[_Sound] = None  # its sound, once it has started playing
        self._free_to_talk = asyncio.Event()  # not set while the bot is holding back
        self._free_to_talk.set()
        self._hold_limit: Optional[asyncio.TimerHandle] = None
        # The sentences of the current reply that have started playing. If the
        # bot is interrupted, this is what people actually heard.
        self.spoken: list[str] = []
        self._task = asyncio.create_task(self._run())  # keeps playing whatever gets queued

    @property
    def busy(self) -> bool:
        """True while the bot is talking or has more lined up to say."""
        return self._current is not None or not self._queue.empty()

    @property
    def talking(self) -> bool:
        """True while a sentence is part-way through, even if it's paused."""
        return self._sound is not None

    @property
    def nearly_done(self) -> bool:
        """True if everything has been said, bar the tail end of the last sentence."""
        if not self._queue.empty():
            return False
        if self._current is None:
            return True
        length = self._current[0].seconds
        return self._sound is not None and length > 0 and length - self._sound.played < TAIL_S

    def say(self, clip: Clip, sentence: str = "") -> None:
        """Add a clip to the end of the queue. ``sentence`` is what it says, if
        it's part of a reply. A fixed line, like the greeting, isn't."""
        self._queue.put_nowait((clip, sentence))

    def hold(self) -> None:
        """Go quiet while someone else is talking, without losing what's left to say."""
        if not self._free_to_talk.is_set():
            return  # already waiting
        self._free_to_talk.clear()
        vc = self._vc()
        if vc and vc.is_playing():
            vc.pause()
        # If nobody ever tells us they've finished, don't stay silent for good.
        self._hold_limit = asyncio.get_running_loop().call_later(self.max_hold_s, self.carry_on)

    def carry_on(self) -> None:
        """They've finished: pick up where we left off."""
        if self._hold_limit:
            self._hold_limit.cancel()
            self._hold_limit = None
        if self._free_to_talk.is_set():
            return
        self._free_to_talk.set()
        vc = self._vc()
        if vc and vc.is_paused():
            vc.resume()

    def stop(self) -> None:
        """Go quiet: throw away everything queued and cut off the current sentence."""
        while not self._queue.empty():
            self._queue.get_nowait()
        self._current = self._sound = None
        vc = self._vc()
        if vc and (vc.is_playing() or vc.is_paused()):
            # Careful: on the listening voice client, stop() also stops *hearing*
            # people, which would leave the bot deaf after every interruption.
            # stop_playing() only cuts off the voice.
            getattr(vc, "stop_playing", vc.stop)()

    async def wait_until_heard(self) -> None:
        """Wait until the bot has started saying its reply. It may be holding
        back because someone is talking."""
        while self.busy and not self.spoken:
            await asyncio.sleep(0.05)

    async def wait_idle(self) -> None:
        """Wait until the bot has finished talking."""
        while self.busy:
            await asyncio.sleep(0.1)

    async def _run(self) -> None:
        """Runs in the background for as long as the bot is in the channel,
        playing each queued sentence and waiting for it to finish."""
        while True:
            self._current = item = await self._queue.get()
            try:
                await self._until_ready(item)
                if self._current is item:  # stop() may have dropped it while we waited
                    await self._play(*item)
            except Exception:
                # One sentence that won't play mustn't silence the bot for good.
                log.exception("Couldn't play a sentence")
            finally:
                if self._current is item:
                    self._current = None
                self._sound = None

    async def _until_ready(self, item: Tuple[Clip, str]) -> None:
        """Wait while someone else is talking, or while the voice connection is
        gone: what the bot says then would be lost."""
        waited = 0.0
        while self._current is item:
            vc = self._vc()
            if not self._free_to_talk.is_set():
                await self._free_to_talk.wait()
            elif vc and vc.is_connected():
                return
            elif waited < RECONNECT_S:
                await asyncio.sleep(0.1)
                waited += 0.1
            else:
                log.warning("The voice connection didn't come back, so nobody heard the rest of this")
                self.stop()

    async def _play(self, clip: Clip, sentence: str) -> None:
        """Play one sentence and wait until it ends."""
        vc = self._vc()
        loop = asyncio.get_running_loop()
        done = asyncio.Event()

        # Discord calls this from another thread when the sentence ends,
        # so we pass the "done" signal back to our own loop safely.
        def after(error: Optional[Exception]) -> None:
            if error:
                log.warning("Playback error: %s", error)
            loop.call_soon_threadsafe(done.set)

        # The clip goes into a temporary file for FFmpeg to read. (Feeding it
        # through a pipe instead makes discord.py print a scary-looking
        # "broken pipe" error whenever a sentence is cut off mid-way.)
        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as f:
            f.write(clip.audio)
        try:
            # FFmpeg converts the sound file into the format Discord plays, and
            # applies the mood's finishing touches (pitch, warmth...) on the way.
            # "-loglevel error" keeps FFmpeg quiet unless something actually goes wrong.
            options = "-loglevel error" + (f' -af "{clip.filters}"' if clip.filters else "")
            sound = _Sound(discord.FFmpegPCMAudio(f.name, stderr=None, options=options), volume=self.volume)
            vc.play(sound, after=after)
            self._sound = sound
            if sentence:
                self.spoken.append(sentence)
            await done.wait()
        except discord.ClientException as e:
            log.warning("Could not play clip: %s", e)
        finally:
            try:
                os.remove(f.name)
            except OSError:
                pass  # FFmpeg may still be letting go of it; the system clears temp files anyway

    def close(self) -> None:
        """Stop talking and shut down the background player."""
        self.stop()
        if self._hold_limit:
            self._hold_limit.cancel()
        self._task.cancel()
