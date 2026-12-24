"""Keeps track of who has agreed to let the bot listen to them (/optin), and
who has asked it not to (/optout).

This is saved in data/consent.json as lists of Discord user IDs for each
server. Nothing else about anyone is stored.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Dict, Set


class ConsentStore:
    def __init__(self, path: Path, ask_first: bool = True) -> None:
        self.path = path
        # Normally the bot only listens to people who have opted in. With
        # privacy.require_opt_in switched off in config.yaml, it listens to
        # everyone who hasn't opted out.
        self.ask_first = ask_first
        # Checked from the audio thread and changed from the bot's main loop, so guard it.
        self._lock = threading.Lock()
        # "<server ID>" -> IDs of people who opted in, "<server ID> opted out" -> those who opted out
        self._data: Dict[str, Set[int]] = {}
        if path.exists():
            raw = json.loads(path.read_text(encoding="utf-8"))
            self._data = {g: set(ids) for g, ids in raw.items()}

    def allowed(self, guild_id: int, user_id: int) -> bool:
        """May the bot listen to this person on this server?"""
        with self._lock:
            if self.ask_first:
                return user_id in self._data.get(str(guild_id), ())
            return user_id not in self._data.get(f"{guild_id} opted out", ())

    def set(self, guild_id: int, user_id: int, value: bool) -> None:
        """Opt someone in (True) or out (False), and save straight away."""
        with self._lock:
            for name, listed in ((str(guild_id), value), (f"{guild_id} opted out", not value)):
                ids = self._data.setdefault(name, set())
                (ids.add if listed else ids.discard)(user_id)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            # Write to a temporary file first, then swap it in. That way a crash
            # halfway through writing can't leave a broken, half-written file.
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps({g: sorted(v) for g, v in self._data.items() if v}, indent=1), encoding="utf-8")
            tmp.replace(self.path)
