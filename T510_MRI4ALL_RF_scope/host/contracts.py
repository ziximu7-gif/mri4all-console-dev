"""Explicit local contracts, not implementations of the vendor TCP protocol."""
import struct


def channel_mask(channels):
    if isinstance(channels, (str, bytes)):
        raise ValueError('Channels must be an iterable of integer IDs')
    try:
        channels = iter(channels)
    except TypeError as error:
        raise ValueError('Channels must be an iterable of integer IDs') from error
    mask = 0
    for channel in channels:
        if isinstance(channel, bool) or not isinstance(channel, int) or not 0 <= channel < 8:
            raise ValueError("Channel IDs must be integers 0..7")
        if mask & (1 << channel):
            raise ValueError("Duplicate channel")
        mask |= 1 << channel
    return mask


def pack_iq_word(i, q):
    if any(isinstance(v, bool) or not isinstance(v, int) or not -32768 <= v <= 32767
           for v in (i, q)):
        raise ValueError("I and Q must fit signed 16 bits")
    return ((q & 0xffff) << 16) | (i & 0xffff)


def decode_iq16_le(data):
    try:
        data = memoryview(data).cast('B')
    except (TypeError, ValueError) as error:
        raise ValueError('IQ data must be a contiguous binary buffer') from error
    if len(data) % 4:
        raise ValueError("An IQ16 frame is 4 bytes")
    return [complex(i, q) for i, q in struct.iter_unpack("<hh", data)]


def require_board_contract(contract):
    """Presence/type/review check only, NOT proof of real-board safety or validity."""
    if not isinstance(contract, dict):
        raise ValueError('Board contract must be a JSON object')
    required = (
        "hardware_revision", "exact_part", "validated_pin_constraints",
        "clock_initialization", "rfdc_adc_configuration", "rfdc_dac_configuration",
        "stream_packing", "cdc_and_rate_adaptation", "marga_base_address",
        "gpio_voltage_and_polarity", "boot_image_and_device_tree",
        "calibrated_tx_rx_latency", "external_hardware_interlock",
    )
    missing = [key for key in required if not isinstance(contract.get(key), str)
               or not contract[key].strip()]
    if missing:
        raise ValueError("Board deployment unavailable; unresolved: " + ", ".join(missing))
    if contract.get("hardware_verified") is not True:
        raise ValueError("Contract is populated but has not been verified on hardware")
    if contract.get('status') != 'READY_FOR_BOARD_REVIEW':
        raise ValueError('Board contract status must be READY_FOR_BOARD_REVIEW')
    return True
