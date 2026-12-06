# T510 RF-scope FID bench bridge

This is a fixed, released Pulseq 1.3 FID task, not a general Imported Pulseq
imaging task. It uses the actual `T510_MRI4ALL_RF_scope` directory already in
the checkout, and its own client in an isolated Python interpreter. The
MRI4ALL GPA-FHDO client, existing Koma and MaRCoS queue modes remain untouched.
The reviewed Python source inventory and FID are pinned; changing the package
requires review and regeneration of the manifest. No firmware is installed.

Default mode is local simulation via the package's original socketpair and
synthetic RX8 server. It never uses the board. A real shot requires both GUI
checkboxes, hardware simulation False and scanner IP 192.168.2.99. The original task still accepts only the released 47-word FID (same SHA-256 as
the reported board shot). Phase 4.5e2 adds the separately pinned generated FID
recipe described below.
The package compiler and RF-only program preflight run before network access.
The adapter uses the package's protocol helpers and run_capture (RX8), checks
the exact RF-scope profile, ABI, image name, idle state, RF center, limits and
physical gradient/TX-gate disable state on the same connection. Fix2 accepts
an explicitly boolean server `gradient_timing` capability (true or false),
which is distinct from actual use of gradient timing in this fixed shot.
Each approved exact 47-word payload is checked with both server preflight
policies, including mandatory gradient_timing=False; neither may rewrite any
word or contain gradient transactions. The worker then sends one run_seq_rx8.
`bench_gradient_timing` remains false and the actual server flag is preserved
in status_before/status_after. No
initialization, reset, gradient calibration, direct output or protocol fallback.

**RF/ADC bench only**: use the already commissioned isolated board configuration
from the package README. Disconnect external amplifiers, coils, gradient
hardware and magnet; use suitable RF loads and ADC-safe signals. Board status
is not proof of wiring or physical RF safety. Never use on a person. Do not
change firmware or defeat interlocks. A STOP or worker timeout requests local
termination/connection closure, NOT a verified emergency stop. On failure or
ambiguous execution inspect the board's state/log before any new shot. No
automatic retry; an attempt marker persists even if capture fails.

Add Sequence -> T510 RF-scope FID (bench); first run with both checkboxes off.
For an authorized bench shot, create a NEW task and enable both checkboxes.
The GUI currently has no arbitrary Pulseq 1.4/1.5 RF-scope admission. This fixed
FID is deliberately not inserted into the spatial Cartesian sequence library.

Completed tasks contain seq/execution.seq, rawdata/raw.npy (RX0 complex[512]),
rawdata/raw_rx8.npy (complex[8,512]), other/capture.npz (original package layout),
other/machine_code.bin, other/t510_rf_scope.json, worker log and plot. The task
uses recon_mode=bypass; no image, no MRD conversion, no MRpro. Synthetic captures
are explicitly labelled, including the plot and metadata. No sample values
are inferred when the device fails. FID contains no spatial encoding.

Tests run offline: `uv run --locked pytest -vs -x --tb=short tests/test_t510_rf_scope.py`
and `QT_QPA_PLATFORM=offscreen uv run --locked pytest -vs -x --tb=short tests/test_t510_rf_scope_gui.py`.
The second test needs Qt and the real GUI sequence registry. The first includes
an actual package compile and a simulated board profile on a local socketpair.


## Phase 4.5e2: MRI4ALL-authored FID

Add Sequence -> **MRI4ALL FID (T510 bench)**, not the older released-FID
entry. Every new task generates `seq/execution.seq` using the pinned official
PyPulseq 1.5.0.post2 package. It generates an independent rectangular RF pulse
(10 us, 312.5 Hz nominal, 0 phase/offset), 100 us initial delay, 160 us
recovery delay, 512 samples at 15.625 us, and no gradients. The RF center is
400.2283 MHz on the bench board; the Pulseq frequency offset is zero.
No external source waveform is copied. The original bundle is still checked
for integrity because its compiler and transport are reused.

The official reader validates the actual serialized 1.5 events, timing and
raster. The restricted translator reconstructs a genuine 1.3 compatible
representation (`seq/t510_execution.seq`), not just an edited version header.
It accepts only the exact 10-us RF/ADC recipe, no extensions, gradients or
changed offsets. Its 47-word program SHA-256 must equal
`0e3af68afe1012f6f2b99ffbf5990706d79464b8881af7d251084818f2f6a903`.
The original T510 compiler generated this hash offline; relative to the
released 20-us FID only two delay instruction words differ. The longest TX
gate is 1475 ticks; the original is 2703 ticks. Both server gradient-timing
policies must accept the identical unmodified RF-only program.

The same worker uses the same validated board state, idle check, timeout,
no-retry rule and single `run_seq_rx8` command as before. No new transport,
firmware, config or dependencies. `execution_sha256` identifies the original
1.5 source; `sequence_sha256` identifies the 1.3 compiler input. The report
records `sequence_origin=mri4all_generated_pypulseq_1_5` and `rf_pulse_us=10`.
Raw signal files and reconstruction bypass are unchanged. The new GUI entry
is for a fixed independently generated preset, not arbitrary 1.5 imports,
not MRI spatial encoding, and not a calibrated flip-angle or patient scan.
Default mode remains synthetic. Both real-mode confirmations and the
previously commissioned isolated bench conditions are required. The 10-us
program has not yet been measured on the board.

Offline test command:
`QT_QPA_PLATFORM=offscreen uv run --locked pytest -vs -x --tb=short tests/test_t510_generated_fid.py tests/test_t510_rf_scope.py tests/test_t510_rf_scope_gui.py`.
The native-generation test must pass (not skip) in the VM's locked environment
before submitting a real shot. The other tests use the real bundled compiler
and in-process simulated board, including both timing capabilities and
rejection of modified programs before socket access.
