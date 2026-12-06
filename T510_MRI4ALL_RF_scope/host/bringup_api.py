"""Access to our candidate CSR, not a vendor API or a physical MMIO driver."""
from host.marga_access import _u32


class BringupControl:
    supported_abis = (0x10000, 0x10001)

    def __init__(self,bus):
        self.bus=bus

    def probe(self):
        design=_u32(self.bus.read32(0));abi=_u32(self.bus.read32(4))
        if design!=0x54353130 or abi not in self.supported_abis:
            raise RuntimeError('Candidate CSR identity/ABI mismatch; this is NOT board model detection')
        return dict(design_id=design,abi=abi,armed_request=bool(self.bus.read32(8)&1),
                    status=_u32(self.bus.read32(12)),faults=_u32(self.bus.read32(16)))

    def read_fault_detail(self):
        state=self.probe()
        bits=state['faults']
        return dict(raw=bits,core=bits&0xff,rx=(bits>>8)&3,tx=(bits>>10)&31,
                    rfdc_adc=(bits>>15)&7 if state['abi']==0x10001 else None,
                    rfdc_tx=(bits>>18)&15 if state['abi']==0x10001 else None)

    def upload_receipt(self):
        return dict(count=_u32(self.bus.read32(0x2c)),digest=_u32(self.bus.read32(0x30)),
                    order_ok=bool(self.bus.read32(0x34)&1))

    def commit_expected_receipt(self,count,digest):
        if type(count) is not int or not 1<=count<=65536:
            raise ValueError('Expected program count must be 1..65536')
        _u32(digest)
        self.probe()
        if self.bus.read32(8)&1:raise RuntimeError('Cannot change expected receipt while armed')
        self.bus.write32(0x24,count);self.bus.write32(0x28,digest)
        if not self.bus.read32(0x34)&2:raise RuntimeError('Candidate hardware upload receipt does not match')

    def request_arm(self,*,bench_authorized=False):
        if bench_authorized is not True:
            raise RuntimeError('Read-only by default; explicit isolated-bench authorization required')
        state=self.probe()
        if state['faults'] or not state['status']&2 or not self.bus.read32(0x34)&2:
            raise RuntimeError('Candidate digital prerequisites are not satisfied')
        self.bus.write32(8,1)
        if not self.bus.read32(8)&1:raise RuntimeError('ARM request was not accepted')

    def disarm(self):
        self.probe()
        self.bus.write32(8,0)

    def read_capture_snapshot(self):
        """Index halves are latched together; captured_pairs is a separate live read."""
        low=_u32(self.bus.read32(0x18));high=_u32(self.bus.read32(0x1c))
        return dict(last_valid_input_index=(high<<32)|low,captured_pairs=_u32(self.bus.read32(0x20)))
