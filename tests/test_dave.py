"""The voice connection: the DAVE decrypt step, with a stand-in session (a real
one needs a live call), keeping the connection open, and leaving after it was lost."""
import asyncio
import time
from types import SimpleNamespace

import davey
import pytest
from discord.ext import voice_recv
from discord.ext.voice_recv.rtp import OPUS_SILENCE
from discord.utils import MISSING
from discord.voice_state import ConnectionFlowState

from kikomi import dave_recv
from kikomi.dave_recv import DaveVoiceRecvClient


class FakeSession:
    def __init__(self, fail=False, passthrough=False):
        self.fail, self.passthrough, self.calls = fail, passthrough, []

    def decrypt(self, user_id, media_type, payload):
        self.calls.append((user_id, media_type, payload))
        if self.fail:
            raise RuntimeError("no key")
        return b"opus:" + payload

    def can_passthrough(self, user_id):
        return self.passthrough


def client(session, version=1):
    c = object.__new__(DaveVoiceRecvClient)
    c._connection = SimpleNamespace(dave_session=session, dave_protocol_version=version)
    c._ssrc_to_id = {100: 555}
    return c


def test_unencrypted_call_passes_through():
    assert client(None, version=0)._dave_decrypt(100, b"abc") == b"abc"


def test_decrypts_with_the_senders_key():
    s = FakeSession()
    assert client(s)._dave_decrypt(100, b"abc") == b"opus:abc"
    assert s.calls == [(555, davey.MediaType.audio, b"abc")]


def test_silence_and_unknown_senders():
    s = FakeSession()
    c = client(s)
    assert c._dave_decrypt(100, OPUS_SILENCE) == OPUS_SILENCE
    assert c._dave_decrypt(999, b"abc") == OPUS_SILENCE
    assert s.calls == []


def test_failures_become_silence():
    # Even while encryption is being switched on: passing on a chunk that
    # couldn't be unlocked crashes the audio decoder, and the bot goes deaf.
    assert client(FakeSession(fail=True))._dave_decrypt(100, b"abc") == OPUS_SILENCE
    assert client(FakeSession(fail=True, passthrough=True))._dave_decrypt(100, b"abc") == OPUS_SILENCE


def test_the_connection_is_kept_open_while_nobody_talks(monkeypatch, caplog):
    assert dave_recv.KEEP_ALIVE_S <= 15  # some routers forget a quiet connection after 30 seconds
    monkeypatch.setattr(dave_recv, "KEEP_ALIVE_S", 0.02)
    sent, listeners, network = [], [], ["up"]

    def send_packet(packet):
        sent.append(packet)
        if network == ["down"]:
            raise OSError("A socket operation was attempted to an unreachable network")

    def sent_during(seconds):
        before = len(sent)
        time.sleep(seconds)
        return len(sent) - before

    c = client(None, version=0)
    vars(c._connection).update(mode="aead_xchacha20_poly1305_rtpsize", secret_key=[0] * 32, is_connected=lambda: True,
                               send_packet=send_packet, add_socket_listener=listeners.append,
                               remove_socket_listener=listeners.remove)
    c._reader = MISSING
    c.listen(voice_recv.BasicSink(lambda user, data: None))
    assert 3 <= sent_during(0.5) <= 30
    listeners[0](sent[0])  # Discord may send them back
    assert not caplog.records
    network[:] = ["down"]
    assert 3 <= sent_during(0.5) <= 30  # it doesn't try again without a pause
    network[:] = ["up"]
    assert 3 <= sent_during(0.5) <= 30
    c.stop_listening()
    time.sleep(0.2)
    assert not listeners and sent_during(0.2) == 0


@pytest.mark.parametrize("situation, old_python", [
    ("disconnected by someone", False), ("only just lost", False),
    ("trying to get back in", False), ("trying to get back in", True)])
def test_leaving_after_the_connection_was_lost(situation, old_python, monkeypatch):
    # This is the library's own connection code; only Discord is pretend. It
    # used to wait 30 seconds for Discord to confirm something it never would,
    # and its attempts to get back in threw out the next connection.
    if old_python:  # in Python 3.10, asyncio has a TimeoutError of its own, which the library misses
        class OldTimeoutError(Exception):
            pass

        async def wait_for(*args, wait_for=asyncio.wait_for, error=asyncio.TimeoutError, **kw):
            try:
                return await wait_for(*args, **kw)
            except error:
                raise OldTimeoutError from None

        monkeypatch.setattr(asyncio, "wait_for", wait_for)
        monkeypatch.setattr(asyncio, "TimeoutError", OldTimeoutError)

    async def scene():
        loop, connections = asyncio.get_running_loop(), {}
        we_left = {"channel_id": None, "user_id": "99", "session_id": "s"}

        class Guild:
            id = 1
            voice_client = property(lambda self: connections.get(1))

            async def change_voice_state(self, channel):
                if situation == "only just lost":  # otherwise we're out already, and Discord has nothing to say
                    loop.create_task(vc.on_voice_state_update(we_left))

        library = SimpleNamespace(loop=loop, _remove_voice_client=lambda key: connections.pop(key, None))
        channel = SimpleNamespace(id=9, guild=Guild(), _get_voice_client_key=lambda: (1, "guild_id"))
        vc = connections[1] = DaveVoiceRecvClient(SimpleNamespace(_connection=library, loop=loop), channel)
        vc._connection.state = ConnectionFlowState.connected
        trying_again = vc._connection._runner = loop.create_task(asyncio.sleep(60))
        if situation == "disconnected by someone":
            await vc.on_voice_state_update(we_left)
            assert not connections  # the library has tidied up
        elif situation == "trying to get back in":
            await vc._connection.disconnect(cleanup=False)
            assert connections and not vc.is_connected()

        started = time.monotonic()
        await vc.disconnect(force=True)
        assert time.monotonic() - started < 5 and not connections
        await asyncio.sleep(0)
        assert trying_again.cancelled() or situation == "disconnected by someone"
        trying_again.cancel()

    asyncio.run(scene())
