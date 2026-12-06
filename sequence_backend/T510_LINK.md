# Phase 4.5a-GUI: T510 read-only command dispatch

This is a non-imaging diagnostic sequence, selectable through the existing
MRI4ALL sequence registry / Add Sequence menu. It is the first GUI-to-device
command milestone, not a Pulseq waveform execution backend. The existing
Imported Pulseq library, geometry compiler, Koma, MRD and MRpro paths are
unchanged. No old sequence or FLOCRA parser is modified.

## Offline installation and verification

Run from the MRI4ALL repository root, with the project environment intact:

```sh
bash ~/MRI_Share/phase4_5a_gui.sh --check
bash ~/MRI_Share/phase4_5a_gui.sh
uv run --locked pytest -vs -x --tb=short tests/test_t510_link.py
QT_QPA_PLATFORM=offscreen uv run --locked pytest -vs -x --tb=short tests/test_t510_link_gui.py
```

Expected: 37 transport/contract tests and 10 registry/codec/Qt tests. All tests
use socket doubles; none connects to the device. Actual registry and Qt
integration require the VM. The preflight checks local registry, menu,
acquisition service, bypass recon, configuration and codec interfaces. No
service restart, dependency installation, configuration change or Git remote
operation is performed by the script.

## GUI acceptance (only with device owner's read-only query approval)

1. Confirm all scans are idle and no other client is querying the device.
   Stop the separate communication test session before this manual check.
2. Restart the GUI and acquisition service after the offline tests pass; do
   not restart during a scan. The registration menu is loaded at process
   startup. Keep the existing reconstruction service.
3. Set Configuration > General > Scanner IP (internal) to 192.168.2.99;
   Hardware Simulation = False. This test has an explicit target IP guard,
   and uses the installed `external.marcos_client.local_config.port`.
4. Open an exam, use the existing Add Sequence list, choose
   `T510 Link Test (read-only)`. Edit its parameters, confirm the idle-device
   permission checkbox, apply the parameters, then schedule this task only.
   Do not schedule an actual imaging/calibration sequence as part of this test.
5. Read the acquisition journal (`journalctl -u mri4all_acq -f`). The
   expected success markers are T510_LINK TCP_CONNECTED, QUERY are_you_real,
   and PROTOCOL_OK server_type=hardware. The existing reconstruction bypass
   should complete the task. The result viewer displays a text diagnostic
   plot, not fabricated ADC data. The JSON report is in
   `other/t510_link.json` in the completed task folder.

The only network request is the existing MaRCoS `construct_packet({'are_you_real': 0}, 0)`
followed by `send_packet`. The response must have the normal reply header,
matching protocol major version, no server errors and `are_you_real` equal
to `hardware`. One bounded TCP connection, five-second absolute I/O budget,
64 KiB reply limit, no automatic retry and no simulation fallback. A STOP
marker prevents new I/O once observed; it is not a hardware emergency stop.
No Experiment, GPA initialization, gradient calibration, reset, waveform
upload, RF/gradient output, ADC enable or execution command is invoked by
this code. Only use the approved query with a device whose server implements
its documented read-only semantics; the client cannot guarantee how an
unknown firmware interprets a packet. A reported hardware identity is not
cryptographic device authentication or validation of scanner safety.

## Next: real sequence execution adapter

The actual execution protocol, native T510 command vocabulary, receiver
sample clock, channel packing, waveform/ADC/RF mappings, abort semantics and
interlocks must be confirmed against the device implementation. Use the
existing final signed execution.seq + ADCEventTable, then build and validate
the target instruction representation offline. Do not equate a successful
identity reply with waveform upload or actual ADC acquisition. Only after
that validation should a minimal approved receive-only Pulseq run use the
new transport and feed the existing AcquisitionData / ISMRMRD / MRpro stack.
