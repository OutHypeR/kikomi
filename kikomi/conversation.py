"""The bot's memory of the conversation on one server.

Several people can talk to the bot at once, so each time it replies, it sees
everything said since its last reply as one block of lines, like:

    Ana: hey nova
    Ben: ask her about the game

What the bot is answering is called a turn. People can type to the bot while
it's talking in voice, so two turns can be in progress at once. Each one is
only added to the memory when it's finished, question and answer together, so
the two can't get mixed up.

Everything is kept in memory only. It's gone when the bot restarts or
someone runs /reset, and nothing is ever written to disk.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Dict, List, Optional, Set


@dataclass
class Line:
    """One thing someone said."""

    name: str
    text: str
    user_id: Optional[int] = None  # who said it, so /optout can take it back
    for_bot: bool = True  # False for things said near the bot but not to it
    waiting: bool = True  # is someone waiting for an answer to this?
    typed: bool = False  # an @mention in a text channel, rather than speech

    def __str__(self) -> str:
        # The AI is told not to answer lines marked "(overheard)".
        return f"{self.name}: {self.text}" if self.for_bot else f"(overheard) {self.name}: {self.text}"


@dataclass
class Turn:
    """Something the bot is answering."""

    lines: List[Line]  # what people said
    messages: List[Dict[str, str]]  # what to send to the AI: the conversation so far, then those lines
    life: int  # /reset starts a new life; a turn from an earlier one is no longer remembered
    answer: Optional[Dict[str, str]] = None  # the bot's reply, once it's in the memory

    @property
    def text(self) -> str:
        return "\n".join(map(str, self.lines))

    @property
    def askers(self) -> Set[int]:
        """The people this turn is an answer to."""
        return {line.user_id for line in self.lines if line.waiting and line.user_id is not None}


class Conversation:
    # In "wake" mode people chat without the bot answering. We keep the last 20
    # things said, so it has some context when someone does call its name.
    MAX_PENDING = 20

    def __init__(self, max_turns: int = 30) -> None:
        self.max_turns = max_turns  # how many back-and-forth messages to remember
        # The conversation so far, in the format the AI expects:
        # {"role": "user" or "assistant", "content": "..."}
        # It always goes question, answer, question, answer...
        self.history: List[Dict[str, str]] = []
        self.pending: List[Line] = []  # what's been said since the bot last replied
        self._life = 0

    # ---- what people say ----------------------------------------------------

    def hear(self, speaker: str, text: str, addressed: bool = True, user_id: Optional[int] = None) -> None:
        """Remember that someone said something out loud.

        ``addressed`` is False for things said near the bot but not to it. They
        are marked "(overheard)" so the AI knows not to answer them later.
        """
        self.pending.append(Line(speaker, text, user_id, for_bot=addressed, waiting=addressed))
        self._trim_pending()

    def waiting_for(self, user_id: int) -> bool:
        """Has this person asked something the bot hasn't got round to yet?"""
        return any(line.waiting and line.user_id == user_id for line in self.pending)

    # ---- answering ----------------------------------------------------------

    def take_turn(self) -> Optional[Turn]:
        """The bot is about to answer out loud: take everything said since its
        last reply. None if nobody is waiting for an answer."""
        if not any(line.waiting for line in self.pending):
            return None
        lines, self.pending = self.pending, []
        return self._new_turn(lines)

    def take_typed(self, author: str, text: str) -> Turn:
        """The bot is about to answer someone who typed to it. What it overheard
        in voice goes along as background, but anything asked out loud stays
        where it is, for the bot to answer out loud."""
        overheard = [line for line in self.pending if not line.for_bot]
        self.pending = [line for line in self.pending if line.for_bot]
        return self._new_turn([*overheard, Line(author, text, typed=True)])

    def reply(self, turn: Turn, text: str) -> None:
        """Remember a finished turn, with what the bot said. If it turns out
        people didn't hear all of it, call this again with what they did hear."""
        text = text.strip()
        if not text or turn.life != self._life:
            return
        if turn.answer:
            turn.answer["content"] = text
            return
        turn.answer = {"role": "assistant", "content": text}
        self.history += [{"role": "user", "content": turn.text}, turn.answer]
        self._trim_history()

    def unanswered(self, turn: Turn, waiting: bool) -> None:
        """The bot didn't get to say anything in this turn, so put what people
        said back, to go with the next one. ``waiting`` is whether the bot
        should still answer it, or only knows about it."""
        if turn.answer or turn.life != self._life:
            return
        # Someone whose typed message failed was told to try again, so that isn't kept.
        lines = [replace(line, waiting=line.waiting and waiting) for line in turn.lines if not line.typed]
        self.pending = lines + self.pending
        self._trim_pending()

    # ---- forgetting ---------------------------------------------------------

    def set_aside(self) -> None:
        """Nobody wants an answer any more (someone ran /stop): what's been said
        so far is only background now."""
        for line in self.pending:
            line.for_bot = line.waiting = False

    def forget(self, user_id: int) -> None:
        """Drop anything this person said that the AI hasn't seen yet (they ran /optout)."""
        self.pending = [line for line in self.pending if line.user_id != user_id]

    def reset(self) -> None:
        """Forget everything."""
        self.history.clear()
        self.pending.clear()
        self._life += 1

    # ---- the details --------------------------------------------------------

    def _new_turn(self, lines: List[Line]) -> Turn:
        turn = Turn(lines, [dict(message) for message in self.history], self._life)
        turn.messages.append({"role": "user", "content": turn.text})
        return turn

    def _trim_pending(self) -> None:
        """Keep only the most recent lines, dropping background before
        questions that are still waiting for an answer."""
        while len(self.pending) > self.MAX_PENDING:
            oldest = next((i for i, line in enumerate(self.pending) if not line.waiting), 0)
            del self.pending[oldest]

    def _trim_history(self) -> None:
        """Forget the oldest messages once there are too many, leaving room for
        the next question.

        The AI requires the conversation to start with something a person said,
        not with the bot talking, so we also drop any leading bot message.
        """
        extra = len(self.history) - max(self.max_turns - 1, 0)
        if extra > 0:
            del self.history[:extra]
        while self.history and self.history[0]["role"] != "user":
            self.history.pop(0)
