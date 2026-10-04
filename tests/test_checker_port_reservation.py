from contextlib import contextmanager
from pathlib import Path
import tempfile
from unittest.mock import MagicMock, patch

from dala.language_check import local_server


def test_java_handoff_port_is_reserved_without_serializing_other_ports():
    ports=iter([40101,40101,40102,40101])
    def socket():
        value=next(ports);sock=MagicMock()
        sock.__enter__.return_value=sock
        sock.getsockname.return_value=('127.0.0.1',value)
        return sock
    @contextmanager
    def server(*args,reserved_port=None):
        yield reserved_port
    with tempfile.TemporaryDirectory() as tmp, patch('dala.language_check.socket.socket',side_effect=socket), patch('dala.language_check._local_server',server):
        with local_server(tmp) as first:
            # Simulate the OS returning the same currently unbound port during
            # Java's handoff. The advisory reservation must force another port.
            with local_server(tmp) as second:
                assert (first,second)==(40101,40102)
        with local_server(tmp) as reused:
            assert reused==40101
