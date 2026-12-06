"""Read-only T510 identity query for the MRI4ALL acquisition queue.

No experiment, instruction upload, reset, gradient initialization or ADC.
The application uses this only for the explicitly selected diagnostic task.
"""
from __future__ import annotations

import socket
import time

TARGET_IP = '192.168.2.99'
TIMEOUT_S = 5.0
MAX_REPLY_BYTES = 65536


class T510LinkError(RuntimeError):
    pass


def require(condition, message):
    if not condition:
        raise T510LinkError(message)


def checked_endpoint(config, port):
    """Use the already-loaded MRI4ALL scanner configuration, not a second IP."""
    simulation = getattr(config, 'hardware_simulation', None)
    require(simulation is False or (type(simulation) is str and simulation == 'False'),
            'T510 link requires explicitly disabled Hardware Simulation')
    host = getattr(config, 'scanner_ip', None)
    require(host == TARGET_IP, 'Scanner IP must match the intended T510: '+TARGET_IP)
    require(type(port) is int and 1 <= port <= 65535, 'Invalid configured MaRCoS port')
    return host, port


class _BoundedSocket:
    """The existing send_packet interface, with one absolute I/O deadline."""
    def __init__(self, sock, deadline, cancelled):
        self._sock = sock
        self._deadline = deadline
        self._cancelled = cancelled
        self._received = 0

    def _check(self):
        require(not self._cancelled(), 'T510 link cancelled')
        remaining = self._deadline - time.monotonic()
        require(remaining > 0, 'T510 identity query deadline exceeded')
        self._sock.settimeout(remaining)

    def sendall(self, data):
        self._check()
        self._sock.sendall(data)

    def recv(self, size):
        self._check()
        size = min(size, MAX_REPLY_BYTES-self._received+1)
        buf = self._sock.recv(size)
        self._received += len(buf)
        require(self._received <= MAX_REPLY_BYTES, 'T510 identity response exceeds size limit')
        return buf


def _check_reply(reply, codec):
    # test_server.py: a request at packet index 0 has response index 1.
    require(isinstance(reply, (list, tuple)) and len(reply) == 6,
            'T510 response is not a complete MaRCoS reply')
    kind, index, reserved, version, data, status = reply
    require(all(type(x) is int for x in (kind, index, reserved, version))
            and (kind, index, reserved) == (codec.reply_pkt, 1, 0),
            'Unexpected MaRCoS reply header')
    require(0 <= version <= 0xffffff and version >> 16 == codec.version_major,
            'Incompatible MaRCoS protocol major version')
    require(isinstance(status, dict), 'Invalid MaRCoS reply status')
    messages = {}
    for key in ('errors', 'warnings', 'infos'):
        value = status.get(key, [])
        require(isinstance(value, (list, tuple)) and all(isinstance(s, str) for s in value),
                'Invalid MaRCoS '+key+' field')
        messages[key] = list(value)
    require(not messages['errors'], 'MaRCoS rejected identity query: '+repr(messages['errors']))
    require(isinstance(data, dict) and 'are_you_real' in data, 'Identity response missing are_you_real')
    identity = data['are_you_real']
    require(identity == 'hardware', 'Expected hardware identity, received '+repr(identity))
    return dict(server_type=identity, protocol_version='.'.join(map(str,
                (version >> 16, (version >> 8) & 255, version & 255))), messages=messages)


def query_identity(host, port, *, cancelled=lambda: False, notify=lambda message: None):
    """Send the ONE fixed are_you_real query using the installed packet codec.

    A valid hardware response is evidence of application-layer communication,
    not of execution capability or verification of physical hardware identity.
    No retries, arbitrary commands, Experiment calls, or simulation fallback.
    """
    require(host == TARGET_IP and type(port) is int and 1 <= port <= 65535,
            'Unexpected T510 endpoint')
    require(not cancelled(), 'T510 link cancelled before connection')
    # Lazy import: sequence discovery and UI editing never import hardware client.
    from external.marcos_client import server_comms as codec
    packet = codec.construct_packet({'are_you_real': 0}, 0)
    require(isinstance(packet, (list, tuple)) and len(packet) == 5
            and packet[0] == codec.request_pkt == 0 and packet[1:3] == [0, 0]
            and packet[3] == codec.version_full and packet[4] == {'are_you_real': 0},
            'Unexpected identity request encoding; no data sent')
    started = time.monotonic()
    deadline = started + TIMEOUT_S
    stage = 'TCP connect'
    try:
        with socket.create_connection((host, port), timeout=TIMEOUT_S) as sock:
            notify(f'T510_LINK TCP_CONNECTED {host}:{port}')
            stream = _BoundedSocket(sock, deadline, cancelled)
            stream._check()
            stage = 'identity query'
            notify('T510_LINK QUERY are_you_real (read-only)')
            reply = codec.send_packet(packet, stream)
            stream._check()
            result = _check_reply(reply, codec)
    except (OSError, T510LinkError, ValueError, TypeError) as exc:
        raise T510LinkError(f'T510_LINK FAILED at {stage}: {exc}') from exc
    result.update(schema_version=1, status='hardware_identity_reply',
                  host=host, port=port, command='are_you_real',
                  elapsed_s=time.monotonic()-started,
                  scope='read_only_identity', sequence_uploaded=False,
                  waveform_executed=False, adc_samples=0,
                  hardware_execution='not_authorized')
    notify('T510_LINK PROTOCOL_OK server_type=hardware protocol='+result['protocol_version'])
    return result
