"""Check a MaRCoS server using the group's Python client and read-only requests."""
import argparse
from math import isclose
import socket
import sys
from pathlib import Path


package = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(package / "group"), str(package)]
from external.marcos_client import server_comms


class CommandRejected(Exception):
    """The server acknowledged this packet and declined its command."""


def query(connection, index, name, value=0):
    request = server_comms.construct_packet({name: value}, packet_idx=index)
    reply = server_comms.send_packet(request, connection)
    if (not isinstance(reply, list) or len(reply) != 6
            or reply[:4] != [server_comms.reply_pkt, index + 1, 0, server_comms.version_full]
            or not isinstance(reply[4], dict) or not isinstance(reply[5], dict)):
        raise ValueError(f"{name}: invalid MaRCoS reply or packet number")
    if reply[5].get("errors"):
        raise CommandRejected(f"{name}: {reply[5]['errors']}")
    if name not in reply[4]:
        raise ValueError(f"{name}: missing result")
    return reply[4][name]


def check_test_net(connection):
    samples = query(connection, 2, "test_net", 4)
    for name, offset in (("array1", 0), ("array2", 10)):
        values = samples.get(name) if isinstance(samples, dict) else None
        if not isinstance(values, list) or len(values) != 4:
            raise ValueError(f"test_net: expected four numbers in {name}")
        expected = [1.01 * (k + offset) for k in range(4)]
        matches = all(type(v) in (int, float) and isclose(v, e, rel_tol=1e-6)
                      for v, e in zip(values, expected))
        if not matches:
            raise ValueError(f"test_net: unexpected values in {name}: {values}")
        print(f"{name} = {[round(v, 2) for v in values]}")
    print("PASS: upstream test_net reply matches both expected arrays.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("address", nargs="?", default="192.168.2.99")
    parser.add_argument("--port", type=int, default=11111)
    parser.add_argument("--test-net", action="store_true", help="check the upstream server's test_net command instead of T510-specific status")
    args = parser.parse_args()
    with socket.create_connection((args.address, args.port), timeout=5) as connection:
        identity = query(connection, 1, "are_you_real")
        print(f"MaRCoS reply OK from {args.address}:{args.port} | identity = {identity}", flush=True)
        if args.test_net:
            check_test_net(connection)
            return
        state = query(connection, 2, "t510_status")
        hz = query(connection, 3, "rf_center_hz")
    if not isinstance(state, dict) or type(hz) not in (int, float):
        raise ValueError("Invalid T510 status or frequency")
    clocks = state.get("startup_clocks") or {}
    image = clocks.get("image")
    print(f"design_id = {state['design_id']:#010x} | abi = {state['abi']:#x}")
    print(f"armed_request = {state['armed_request']} | faults = {state['faults']}")
    print(f"rf_center_hz = {hz:.0f} ({hz / 1e6:.6f} MHz)")
    print(f"image = {image or '(not reported by this service)'}")
    profile = (identity, image, state["design_id"], state["abi"])
    from host import alpha_fid_scope
    scope = identity == alpha_fid_scope.IDENTITY
    rf_scope = identity == "hardware" and state.get("profile") == "rf-scope"
    expected = ((identity, alpha_fid_scope.IMAGE) if scope or rf_scope
                else ("hardware", "t510_alpha_ocra1_stream.bit"))
    if profile == (*expected, 0x54353130, 0x20000):
        if not clocks.get("sequence_mmcm_locked") or clocks.get("mts_tile_mask") != 15:
            raise ValueError("Four-tile startup clock status is incomplete.")
        for converter in ("dac", "adc"):
            latency = clocks.get(converter, {}).get("mts_latency")
            if (not isinstance(latency, list) or len(latency) != 4
                    or not all(type(item) is int and item >= 0 for item in latency) or len(set(latency)) != 1):
                raise ValueError(f"Invalid {converter.upper()} MTS readback: {latency}")
            print(f"{converter.upper()} MTS = {latency}")
        if scope or rf_scope:
            ready = state["status"] & 0x98 == 0x98 and state["faults"] == 0 and not state["armed_request"]
            if rf_scope:
                print(f"RF/ADC bench profile = rf-scope | J24 required = {state['external_interlock_required']}"
                      f" | physical gradients = {state['physical_gradients']} | gradient timing = {state['gradient_timing']}")
                print(f"Ready for RF/ADC sequence: {ready}")
                if not ready:
                    raise ValueError("The RF/ADC service is connected but board readiness checks failed")
            else:
                print(f"Bare-board FID scope service confirmed. Ready for one FID: {ready}")
        else:
            print("General MRI service confirmed.")
    else:
        print("Link confirmed. General MRI service identity and image not confirmed.")


if __name__ == "__main__":
    try:
        main()
    except CommandRejected as exc:
        sys.exit(f"MaRCoS link OK. Server rejected {exc}")
    except (OSError, ValueError, KeyError) as exc:
        sys.exit(f"MaRCoS check failed: {exc}")
