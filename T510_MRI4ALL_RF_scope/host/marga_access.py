"""Transport-neutral register access candidate for the fixed MaRGA ABI.

This is NOT marcos_server, a network service, /dev/mem driver, or a hardware
simulation. It separates tested register ordering/bounds from unknown board
addresses. OfflineBus never opens a device and never executes an instruction.
"""
from collections import deque
import struct

SPAN=0x80000
PROGRAM_OFFSET=0x40000
PROGRAM_BYTES=0x40000
PROGRAM_WORDS=PROGRAM_BYTES//4
MAX_SEQUENCE_BYTES=16*1024**2
FIFO_CAPACITY=16384
CTRL=0x00
EXEC=0x10
GRADIENT_STATUS=0x14
BUFFER_ERRORS=0x1c
RX_COUNT=0x28
RX_I=0x2c
RX_Q=0x34


def upload_digest(words):
    value=0x4d415247
    for n,word in enumerate(words):
        value=(((value<<5)|(value>>27))&0xffffffff)^(PROGRAM_OFFSET+4*(n % PROGRAM_WORDS))^_u32(word)
    return value


def _u32(value):
    if type(value) is not int or not 0 <= value <= 0xffffffff:
        raise ValueError('Expected an unsigned 32-bit integer')
    return value


def _offset(offset):
    if type(offset) is not int or offset % 4 or not 0 <= offset <= SPAN-4:
        raise ValueError('Unaligned or out-of-range MaRGA-local offset')
    return offset


def _signed_iq16_word(value):
    value=_u32(value)
    signed=value if value<0x80000000 else value-0x100000000
    if not -32768 <= signed <= 32767:
        raise RuntimeError('RX word is not sign-extended IQ16; ABI mismatch')
    return signed


class MargaAccess:
    def __init__(self,bus,receipt_reader=None):
        self.bus=bus
        self.receipt_reader=receipt_reader or getattr(bus,'upload_receipt',None)
        self.loaded=False

    def _read(self,offset):
        return _u32(self.bus.read32(_offset(offset)))

    def _write(self,offset,value):
        self.bus.write32(_offset(offset),_u32(value))

    def load_program(self,data):
        self.loaded=False
        # Reject the entire input before touching registers or BRAM.
        try:
            data=memoryview(data).cast('B')
        except (TypeError,ValueError) as error:
            raise ValueError('Program must be a contiguous binary buffer') from error
        if not data or len(data)%4 or len(data)>PROGRAM_BYTES:
            raise ValueError('Program must contain 1..65536 little-endian uint32 words')
        if not callable(self.receipt_reader):
            raise RuntimeError('No upload receipt reader; upstream MaRGA program BRAM is not AXI-readable')
        if self._read(EXEC)>>24 != 0:
            raise RuntimeError('Sequencer must be IDLE before program loading')
        words=[word[0] for word in struct.iter_unpack('<I',data)]
        self.refill(0, data)
        receipt=self.receipt_reader()
        if (not isinstance(receipt,dict) or type(receipt.get('count')) is not int or
                receipt['count']!=len(words) or type(receipt.get('digest')) is not int or
                receipt['digest']!=upload_digest(words) or receipt.get('order_ok') is not True):
            raise RuntimeError('Program upload receipt mismatch; not a BRAM contents readback')
        self.loaded=True
        return len(words)

    def start(self):
        if not self.loaded:
            raise RuntimeError('No receipt-checked program loaded')
        if self._read(EXEC)>>24 != 0:
            raise RuntimeError('Sequencer is not IDLE')
        if self._read(BUFFER_ERRORS):
            raise RuntimeError('MaRGA reports timed-buffer errors')
        # No T510 clock or RFDC writes occur here. Physical arm/interlocks are
        # outside this class; this operation is NOT a safety approval.
        self.loaded=False
        self._write(CTRL,1)

    def refill(self, first_word, data):
        """Write a bounded slice in ring order. Hardware enforces retired credit."""
        first_slot = first_word % PROGRAM_WORDS
        write_words = getattr(self.bus, "write_words", None)
        if write_words:
            # A caller supplies at most one ring's worth in either preload or
            # refill. Split at the physical end without crossing the AXI map.
            before_wrap = min(len(data), 4 * (PROGRAM_WORDS - first_slot))
            if before_wrap:
                write_words(PROGRAM_OFFSET + 4 * first_slot, data[:before_wrap])
            if before_wrap < len(data):
                write_words(PROGRAM_OFFSET, data[before_wrap:])
        else:
            for index, (word,) in enumerate(struct.iter_unpack("<I", data), first_slot):
                self._write(PROGRAM_OFFSET + 4 * (index % PROGRAM_WORDS), word)

    def read_rx0(self,max_samples):
        if type(max_samples) is not int or not 0 <= max_samples <= FIFO_CAPACITY:
            raise ValueError('max_samples must be an integer in 0..16384')
        if max_samples==0:
            return []
        count=self._read(RX_COUNT)
        if count>>16:
            raise RuntimeError('RX1 is unsupported in this candidate')
        count=count&0xffff
        if count>FIFO_CAPACITY:
            raise RuntimeError('RX count exceeds the fixed ABI FIFO capacity')
        result=[]
        for _ in range(min(count,max_samples)):
            # ABI: Q is non-popping; reading I pops the pair. Never reverse this.
            q=_signed_iq16_word(self._read(RX_Q))
            i=_signed_iq16_word(self._read(RX_I))
            result.append((i,q))
        return result

    def read_rx1(self, max_samples):
        if type(max_samples) is not int or not 0 <= max_samples <= FIFO_CAPACITY:
            raise ValueError("max_samples must be an integer in 0..16384")
        queued = self._read(RX_COUNT) >> 16
        if queued >= FIFO_CAPACITY:
            raise RuntimeError("RX1 count exceeds the MaRGA FIFO capacity")
        result = []
        for _ in range(min(queued, max_samples)):
            q = _signed_iq32_word(self._read(RX_Q + 4))
            i = _signed_iq32_word(self._read(RX_I + 4))
            result.append((i, q))
        return result

    def set_legacy_fpga_clock(self,*_):
        raise RuntimeError('Zynq-7000 SLCR clock commands are not supported on T510')


def _signed_iq32_word(value):
    return value if value < 0x80000000 else value - 0x100000000


class OfflineBus:
    """Fault-injectable register fixture, NOT a sequencer or RFDC emulator."""
    kind='OFFLINE_REGISTER_FIXTURE'

    def __init__(self):
        self.words={}
        self.rx=deque()
        self.trace=[]
        self.receipt_digest_xor=0
        self._load_count=0;self._load_digest=0x4d415247;self._load_order_ok=True

    def read32(self,offset):
        offset=_offset(offset)
        self.trace.append(('read',offset))
        if offset>=PROGRAM_OFFSET:
            raise RuntimeError('Upstream MaRGA program BRAM is not AXI-readable')
        if offset==RX_COUNT:
            return len(self.rx)|(self.words.get(RX_COUNT,0)&0xffff0000)
        if offset in (RX_Q,RX_I):
            if not self.rx:
                raise RuntimeError('Offline fixture was read while RX FIFO empty')
            i,q=self.rx[0]
            result=(q if offset==RX_Q else i)&0xffffffff
            if offset==RX_I:
                self.rx.popleft()
            return result
        return self.words.get(offset,0)

    def write32(self,offset,value):
        offset=_offset(offset); value=_u32(value)
        self.trace.append(('write',offset,value))
        self.words[offset]=value
        if offset>=PROGRAM_OFFSET:
            if offset==PROGRAM_OFFSET:
                self._load_count=0;self._load_digest=0x4d415247;self._load_order_ok=True
            elif offset!=PROGRAM_OFFSET+4*self._load_count:
                self._load_order_ok=False
            old=self._load_digest
            self._load_digest=(((old<<5)|(old>>27))&0xffffffff)^offset^value
            self._load_count+=1
        # Deliberately do NOT claim any program execution after CTRL=1.

    def upload_receipt(self):
        return dict(count=self._load_count,digest=self._load_digest^self.receipt_digest_xor,order_ok=self._load_order_ok)

    def inject_rx(self,pairs):
        pairs=list(pairs)
        if len(self.rx)+len(pairs)>FIFO_CAPACITY:
            raise ValueError('Offline RX fixture capacity exceeded')
        if any(len(p)!=2 or any(type(v) is not int or not -32768<=v<=32767 for v in p) for p in pairs):
            raise ValueError('Expected signed IQ16 pairs')
        self.rx.extend(pairs)
